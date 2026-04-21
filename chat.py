import logging
import time
from dataclasses import dataclass, field
import nerves
import prompts
import json
import re
from google import genai
from google.genai import types
import openai

import os
from dotenv import load_dotenv

load_dotenv()

# --- Model backend setup ---
_model_backend = os.getenv("MODEL_BACKEND", "gemini").lower()

# Gemini client (initialized lazily if needed)
_gemini_client = None
def _get_gemini_client():
    global _gemini_client
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    return _gemini_client

# OpenAI client (initialized lazily if needed)
_openai_client = None
def _get_openai_client():
    global _openai_client
    if _openai_client is None:
        base_url = os.getenv("OPENAI_BASE_URL")
        _openai_client = openai.OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=base_url
        )
    return _openai_client

# Hugging Face client (initialized lazily if needed)
_hf_client = None
def _get_hf_client():
    global _hf_client
    if _hf_client is None:
        _hf_client = openai.OpenAI(
            api_key=os.getenv("HF_TOKEN"),
            base_url="https://router.huggingface.co/v1"
        )
    return _hf_client

# Ollama client (initialized lazily if needed)
_ollama_client = None
def _get_ollama_client():
    global _ollama_client
    if _ollama_client is None:
        _ollama_client = openai.OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1"
        )
    return _ollama_client

# Transformers pipeline cache
_transformers_pipelines = {}

# Puter client (initialized lazily if needed)
_puter_client = None
def _get_puter_client():
    global _puter_client
    if _puter_client is None:
        _puter_client = openai.OpenAI(
            api_key=os.getenv("PUTER_TOKEN"),
            base_url="https://api.puter.com/puterai/openai/v1/"
        )
    return _puter_client


# OpenAI tool schemas for the two agent tools
OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "sql_query",
            "description": "Run a SQL query against the database and return results as a list of dicts. Returns {'output': [...]} on success or {'error': '...'} on failure.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The SQL query to execute."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_schema",
            "description": "Get the expert schema description for a given table. Valid table names: posix, mpiio, stdio, lustre.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The table name to get the schema for (e.g. 'posix', 'mpiio', 'stdio', 'lustre')."
                    }
                },
                "required": ["name"]
            }
        }
    }
]

# Map tool names to functions for OpenAI tool dispatch
_TOOL_DISPATCH = {
    "sql_query": lambda args: nerves.sql_query(args["query"]),
    "get_schema": lambda args: nerves.get_schema_text(args["name"]),
}


completions = 0
@dataclass
class Chat:
    messages: list = field(default_factory=list)
    breakpoint_on_failure: bool = False
    model_backend: str = field(default=None)
    model_name: str = field(default=None)
    validate: bool = True

    # For OpenAI: separate message history in OpenAI chat format
    _openai_messages: list = field(default_factory=list, repr=False)

    #function to get list of facts, if pattern_detected behaviour is on then you need to change it to lambda x: x['analysis']
    fact_list_from_output: callable = field(default=lambda x: x)

    def __post_init__(self):
        if self.model_backend is None:
            self.model_backend = _model_backend
        if self.model_name is None:
            if self.model_backend == "gemini":
                self.model_name = os.getenv("GEMINI_MODEL")
            elif self.model_backend == "openai":
                self.model_name = os.getenv("MODEL_NAME", "gpt-4o")
            elif self.model_backend == "huggingface":
                self.model_name = os.getenv("HF_MODEL")
            elif self.model_backend == "transformers":
                self.model_name = os.getenv("HF_MODEL")
            elif self.model_backend == "ollama":
                self.model_name = os.getenv("OLLAMA_MODEL", "llama3.2")
            elif self.model_backend == "puter":
                self.model_name = os.getenv("PUTER_MODEL", "gpt-5.4-nano")

    #retries run if queries/output fails or other parsing failure
    #max number of retries is max_runs
    def run_until_completion(self, max_runs=10):
        delay = 3 #seconds

        for i in range(max_runs):
            self.messages = [msg for msg in self.messages if msg != None] #i am 80% sure this is google's api's fault, it lets random none messages into my message list and i have to remove it here. it's not predictable.
            response = self.run_once()
            if response == '' or response is None:
                print("empty response received.")
                continue

            #this adds error message onto the message list so that will get treated in the next loop
            validated_response = self.get_validated_response(response)
            if validated_response is not None:
                return validated_response

            #time.sleep(delay) #i dont think i need a delay

        logging.warning(f"Model couldn't fix output after {max_runs} retries. Giving up.")
        return None

    def check_flags(self, flags, max_retries = 10):
        prompt = prompts.prompt_check_flags.format(flags=flags)
        print(prompt)
        self.add_user_msg(prompt)
        for _ in range (max_retries):
            text = self.run_once()
            flagged = self.parse_output_text(text)
            if flagged == None:
                continue
            #logging.debug("breakpoint reached: check_flags flagged")
            if len(flagged) > 0: print("FLAGGED: ", flagged)
            assert flagged.keys() <= flags.keys()
            #more error checking?
            return flagged
        logging.warning("check_flags failed after max retries.")
        return None

    def add_user_msg(self, text: str):
        assert text != None and text != ''
        if self.model_backend == "openai":
            self._openai_messages.append({"role": "user", "content": text})
        else:
            #refer to the confusing genai api docs
            mytextpart = types.Part.from_text(text=text)
            content = types.Content(
                role="user", #if you want to add a system message, change to system (but i don't need that)
                parts=[mytextpart]
            )
            self.messages.append(content)

    def run_once(self) -> str:
        if self.model_backend == "openai":
            return self._run_once_openai()
        elif self.model_backend == "huggingface":
            return self._run_once_hf()
        elif self.model_backend == "transformers":
            return self._run_once_transformers()
        elif self.model_backend == "ollama":
            return self._run_once_ollama()
        elif self.model_backend == "puter":
            return self._run_once_puter()
        else:
            return self._run_once_gemini()

    def _run_once_gemini(self) -> str:
        try:
            response = _get_gemini_client().models.generate_content(
                model=self.model_name or os.getenv("GEMINI_MODEL"),    # e.g., "gemini-1.5-pro"
                contents=self.messages[1:] if len(self.messages[1:]) > 0 else None,
                config=types.GenerateContentConfig(
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        maximum_remote_calls=15
                    ),
                    system_instruction=self.messages[0],
                    max_output_tokens=8096,
                    thinking_config=types.ThinkingConfig(thinking_budget="1024"),
                    # temperature=0.7, top_p=0.9, etc.
                    tools=nerves.agent_tools,
                    #responseSchema = Result #i don't use this because gemini doesn't allow dicts in the schema
                ),
            )
        except Exception as e:
            print(f"Error running completion: {e}")
            print("Waiting 2 seconds then rerunning.")
            time.sleep(2)
            return ""

        global completions
        completions += 1

        main_response = response.candidates[0].content
        self.messages.append(main_response)
        if not hasattr(response, 'text'):
            logging.warning("Model didn't return visible text — possibly spent all tokens on thinking or malformed function call. Returning empty string.")
            return ""
        return response.text

    def _run_once_openai(self) -> str:
        """Run one OpenAI chat completion, handling tool calls in a loop."""
        client = _get_openai_client()
        model_name = self.model_name or os.getenv("MODEL_NAME", "gpt-4o")

        max_tool_rounds = 15  # match Gemini's maximum_remote_calls

        for _ in range(max_tool_rounds):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=self._openai_messages,
                    tools=OPENAI_TOOL_SCHEMAS,
                    tool_choice="auto",
                    max_tokens=8096,
                )
            except Exception as e:
                print(f"Error running OpenAI completion: {e}")
                print("Waiting 2 seconds then rerunning.")
                time.sleep(2)
                return ""

            global completions
            completions += 1

            choice = response.choices[0]
            message = choice.message

            # Append the assistant message to history
            self._openai_messages.append(message.model_dump())

            # If there are tool calls, execute them and continue
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    fn_name = tool_call.function.name
                    fn_args = json.loads(tool_call.function.arguments)

                    if fn_name in _TOOL_DISPATCH:
                        result = _TOOL_DISPATCH[fn_name](fn_args)
                    else:
                        result = {"error": f"Unknown tool: {fn_name}"}

                    # Append tool result to message history
                    self._openai_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result) if not isinstance(result, str) else result,
                    })
                continue  # loop to get next response after tool results

            # No tool calls — return the text content
            if message.content:
                return message.content
            else:
                logging.warning("OpenAI model returned no content and no tool calls.")
                return ""

        logging.warning("OpenAI tool call loop exceeded max rounds.")
        return ""

    def _run_once_hf(self) -> str:
        """Run one Hugging Face chat completion. HF Router supports OpenAI format, but often lacks native tool support."""
        client = _get_hf_client()
        model_name = self.model_name or os.getenv("HF_MODEL")

        max_tool_rounds = 15

        for _ in range(max_tool_rounds):
            try:
                # Try with tools first
                response = client.chat.completions.create(
                    model=model_name,
                    messages=self._openai_messages,
                    tools=OPENAI_TOOL_SCHEMAS,
                    tool_choice="auto",
                    max_tokens=8096,
                )
            except Exception as e:
                if "tool" in str(e).lower() or "function" in str(e).lower():
                    # Fallback to no-tools but rely on manual prompting if the model returned raw text
                    # In a real environment we might want to retry without the 'tools' param
                    try:
                        response = client.chat.completions.create(
                            model=model_name,
                            messages=self._openai_messages,
                            max_tokens=8096,
                        )
                    except Exception as e2:
                        print(f"Error running HF completion (fallback failed): {e2}")
                        return ""
                else:
                    print(f"Error running HF completion: {e}")
                    time.sleep(2)
                    return ""

            global completions
            completions += 1

            choice = response.choices[0]
            message = choice.message
            
            # OpenAI format requires adding the message to history
            self._openai_messages.append(message.model_dump())

            # 1. Handle native tool calls if they worked
            if message.tool_calls:
                for tool_call in message.tool_calls:
                    fn_name = tool_call.function.name
                    fn_args = json.loads(tool_call.function.arguments)
                    result = _TOOL_DISPATCH[fn_name](fn_args) if fn_name in _TOOL_DISPATCH else {"error": f"Unknown tool: {fn_name}"}
                    self._openai_messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": json.dumps(result) if not isinstance(result, str) else result,
                    })
                continue
            
            # 2. Handle manual tool calling (parsing text for JSON tool calls)
            if message.content:
                # Look for a pattern like: {"tool": "name", "args": {...}}
                match = re.search(r'\{\s*"tool_call":\s*"(?P<name>\w+)",\s*"arguments":\s*(?P<args>\{.*?\})\s*\}', message.content, re.DOTALL)
                if match:
                    fn_name = match.group("name")
                    try:
                        fn_args = json.loads(match.group("args"))
                        if fn_name in _TOOL_DISPATCH:
                            result = _TOOL_DISPATCH[fn_name](fn_args)
                            self._openai_messages.append({
                                "role": "user",
                                "content": f"Tool '{fn_name}' returned: {json.dumps(result)}"
                            })
                            continue
                    except:
                        pass

            # No tool calls — return the text content
            if message.content:
                return message.content
            else:
                return ""

        return ""

    def _run_once_transformers(self) -> str:
        """Run one local transformers completion. Handles manual tool calls."""
        import torch
        from transformers import pipeline
        
        global _transformers_pipelines
        model_name = self.model_name
        
        if model_name not in _transformers_pipelines:
            print(f"Loading {model_name} into transformers pipeline...")
            device = "auto"
            if torch.backends.mps.is_available():
                dtype = torch.float16 # MPS prefers float16
            elif torch.cuda.is_available():
                dtype = torch.bfloat16
            else:
                dtype = torch.float32

            _transformers_pipelines[model_name] = pipeline(
                "text-generation",
                model=model_name,
                device_map=device,
                torch_dtype=dtype,
                trust_remote_code=True
            )

        pipe = _transformers_pipelines[model_name]
        
        max_tool_rounds = 15
        for _ in range(max_tool_rounds):
            try:
                outputs = pipe(
                    self._openai_messages,
                    max_new_tokens=4096,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                )
                assistant_msg = outputs[0]["generated_text"][-1]
                content = assistant_msg["content"]
                
                # Update internal history
                self._openai_messages.append({"role": "assistant", "content": content})
                
                global completions
                completions += 1

                # Manual Tool Call Parsing
                if content:
                    match = re.search(r'\{\s*"tool_call":\s*"(?P<name>\w+)",\s*"arguments":\s*(?P<args>\{.*?\})\s*\}', content, re.DOTALL)
                    if match:
                        fn_name = match.group("name")
                        try:
                            fn_args = json.loads(match.group("args"))
                            if fn_name in _TOOL_DISPATCH:
                                result = _TOOL_DISPATCH[fn_name](fn_args)
                                self._openai_messages.append({
                                    "role": "user",
                                    "content": f"Tool '{fn_name}' returned: {json.dumps(result)}"
                                })
                                continue
                        except:
                            pass
                
                return content if content else ""
                
            except Exception as e:
                print(f"Error running local transformers completion: {e}")
                return ""
        
        return ""

    def _run_once_ollama(self) -> str:
        """Run one Ollama completion (local). Uses the same OpenAI-compatible logic."""
        client = _get_ollama_client()
        model_name = self.model_name or os.getenv("OLLAMA_MODEL", "llama3.2")

        max_tool_rounds = 15
        for _ in range(max_tool_rounds):
            try:
                # Local Ollama often doesn't support tools natively via the 'tools' param in older versions,
                # but newer ones might. We'll reuse the HF-style fallback logic.
                response = client.chat.completions.create(
                    model=model_name,
                    messages=self._openai_messages,
                    # We'll try without tools first to be safe, or use the same fallback as HF
                    max_tokens=8096,
                )
            except Exception as e:
                print(f"Error running Ollama completion: {e}")
                time.sleep(2)
                return ""

            global completions
            completions += 1
            choice = response.choices[0]
            message = choice.message
            self._openai_messages.append(message.model_dump())

            # Manual Tool Call Parsing (same as HF)
            if message.content:
                match = re.search(r'\{\s*"tool_call":\s*"(?P<name>\w+)",\s*"arguments":\s*(?P<args>\{.*?\})\s*\}', message.content, re.DOTALL)
                if match:
                    fn_name = match.group("name")
                    try:
                        fn_args = json.loads(match.group("args"))
                        if fn_name in _TOOL_DISPATCH:
                            result = _TOOL_DISPATCH[fn_name](fn_args)
                            self._openai_messages.append({
                                "role": "user",
                                "content": f"Tool '{fn_name}' returned: {json.dumps(result)}"
                            })
                            continue
                    except:
                        pass
            
            if message.content:
                return message.content
            else:
                return ""
        return ""

    def _run_once_puter(self) -> str:
        """Run one Puter completion. Uses the OpenAI-compatible logic."""
        client = _get_puter_client()
        model_name = self.model_name or os.getenv("PUTER_MODEL", "gpt-5.4-nano")

        max_tool_rounds = 15
        for _ in range(max_tool_rounds):
            try:
                # Puter's OpenAI endpoint
                response = client.chat.completions.create(
                    model=model_name,
                    messages=self._openai_messages,
                    max_tokens=8096,
                )
            except Exception as e:
                print(f"Error running Puter completion: {e}")
                time.sleep(2)
                return ""

            global completions
            completions += 1
            choice = response.choices[0]
            message = choice.message
            self._openai_messages.append(message.model_dump())

            # Manual Tool Call Parsing
            if message.content:
                match = re.search(r'\{\s*"tool_call":\s*"(?P<name>\w+)",\s*"arguments":\s*(?P<args>\{.*?\})\s*\}', message.content, re.DOTALL)
                if match:
                    fn_name = match.group("name")
                    try:
                        fn_args = json.loads(match.group("args"))
                        if fn_name in _TOOL_DISPATCH:
                            result = _TOOL_DISPATCH[fn_name](fn_args)
                            self._openai_messages.append({
                                "role": "user",
                                "content": f"Tool '{fn_name}' returned: {json.dumps(result)}"
                            })
                            continue
                    except:
                        pass
            
            if message.content:
                return message.content
            else:
                return ""
        return ""

    def parse_output_text(self, response_text):
        cleaned_text = cleanup_response_text(response_text) #removes <json> etc.
        try:
            json_output = json.loads(cleaned_text)
        except json.JSONDecodeError as parse_err:
            if self.breakpoint_on_failure:
                logging.debug("breakpoint reached: parse_output_text JSON decode failure")
            user_prompt = prompts.json_parse_err.format(parse_err=parse_err, cleaned_text=cleaned_text)
            print(f"JSON Parsing failed: {user_prompt}") #log
            self.add_user_msg(user_prompt)
            return None

        return json_output

    #fact needs to be a dict with both 'query' and 'output' attributes
    def validate_fact(self, fact) -> bool:
        '''runs queries and checks if outputs match'''
        if not isinstance(fact, dict):
            return True
            
        llm_query = fact.get('query')
        llm_output = fact.get('output')
        
        if not llm_query or not llm_output:
            return True # Skip validation if data is missing, rather than crashing

        if llm_query is None or llm_query.strip() == "":
            return True #should i let the llm fill the whole list with empty queries? lol

        true_output_wrapped = nerves.sql_query(llm_query)
        if true_output_wrapped.get('error') is not None:
            err_msg = prompts.output_query_run_err.format(run_err=true_output_wrapped['error'], llm_query=llm_query)
            print(f"Validate query run failed: {err_msg}") #log
            self.add_user_msg(err_msg)
            return False

        true_output = true_output_wrapped['output']
        diff = diff_query_output(true_output, llm_output)
        if diff is not None:
            err_msg = prompts.output_query_match_err.format(llm_query=llm_query, llm_output=llm_output, true_output=true_output)
            print(f"Validate query match failed: {err_msg}") #log
            self.add_user_msg(err_msg)
            return False
        return True

    def get_validated_response(self, response_text):
        parsed_response = self.parse_output_text(response_text)
        if parsed_response is None:
            return None

        # Ensure parsed_response is a list if we are expecting a list of facts
        if not isinstance(parsed_response, list):
            user_prompt = "Error: Your response must be a JSON LIST of objects, e.g. [{\"query\": \"...\", \"output\": [...], \"conclusion\": \"...\"}]. Please reformat."
            self.add_user_msg(user_prompt)
            return None

        if not self.validate:
            return parsed_response

        for fact in self.fact_list_from_output(parsed_response):
            if not isinstance(fact, dict):
                user_prompt = f"Error: The fact '{fact}' is not an object. Each item in the list must be an object with 'query', 'output', and 'conclusion' keys."
                self.add_user_msg(user_prompt)
                return None # Trigger retry

            if self.validate_fact(fact) is False:
                return None

        return parsed_response

def create_chat(sys_prompt: str, user_prompt, breakpoint_on_failure: bool = False, fact_list_from_output: bool = lambda x: x, model_backend: str = None, model_name: str = None, validate: bool = True) -> Chat:
    """Create a Chat instance. model_backend overrides the env variable if provided."""
    backend = model_backend if model_backend is not None else _model_backend

    if backend in ["openai", "huggingface", "transformers", "ollama", "puter"]:
        messages = []  # These use _openai_messages
        chat = Chat(messages=messages, breakpoint_on_failure=breakpoint_on_failure,
                     fact_list_from_output=fact_list_from_output, model_backend=backend, model_name=model_name, validate=validate)
        
        effective_sys_prompt = sys_prompt
        if backend in ["huggingface", "transformers", "ollama", "puter"]:
            effective_sys_prompt += "\n\nNOTE: If native tool calling is not supported, you can manually call tools by outputting a JSON block like THIS (and nothing else in that message):\n{\"tool_call\": \"sql_query\", \"arguments\": {\"query\": \"SELECT ...\"}}\nAvailable tools: sql_query, get_schema."
            
        # Set system prompt in OpenAI format
        chat._openai_messages = [{"role": "system", "content": effective_sys_prompt}]
    else:
        messages = [sys_prompt]
        chat = Chat(messages=messages, breakpoint_on_failure=breakpoint_on_failure,
                     fact_list_from_output=fact_list_from_output, model_backend=backend, model_name=model_name, validate=validate)

    if user_prompt is not None:
        chat.add_user_msg(user_prompt)
    return chat



#-------------------------------------------------- HELPERS BELOW --------------------------------------------------


#this doesn't need to be a class function because it doesn't need to add errors to context
def cleanup_response_text(response_text): #bit of a dirty function
    '''removes <json>, ``` markers that the model might have added by accident, so we can parse with json after'''
    cleaned = re.sub(r"<think>.*?</think>", "", response_text.strip(), flags=re.DOTALL).strip()
    assert cleaned != ""
    
    # Robustly find the JSON block (assuming it's either an array or an object)
    match = re.search(r'(\[.*\]|\{.*\})', cleaned, re.DOTALL)
    if match:
        cleaned = match.group(1).strip()
    
    return cleaned

# this is to compare output against db vs output given by llm
# might need to sort query output so they match up so its easier to compare the two? or match up ours with the llm's?

def round_sig(x, sig_figs):
    """Round a number to the given number of significant figures."""
    if x == 0:
        return 0
    from math import log10, floor
    return round(x, sig_figs - int(floor(log10(abs(x)))) - 1)

from collections.abc import Hashable
def diff_query_output(a, b, sig_figs=1):
    """
    Compare two list-of-dicts objects.
    Numbers are compared up to sig_figs significant figures.
    List order is ignored.
    Returns None if equal, else a string describing the differences.
    """
    assert sig_figs >= 1

    # Helper to normalize dicts: round floats to sig_figs, leave others as-is
    def normalize(d):
        norm = {}
        for k, v in d.items():
            if isinstance(v, (float, int)):
                norm[k] = round_sig(v, sig_figs)
            elif isinstance(v, list):
                norm[k] = tuple(sorted(v))
            else:
                norm[k] = v
        return norm

    # Normalize both lists
    norm_a = [normalize(d) for d in a]
    norm_b = [normalize(d) for d in b]

    # Since order doesn't matter, convert lists of dicts to sets of tuples
    set_a = {tuple(sorted(d.items())) for d in norm_a}
    set_b = {tuple(sorted(d.items())) for d in norm_b}

    if set_a == set_b:
        return None  # they are equal

    return True

#------------------------------------------------------

if __name__ == '__main__':
    print(create_chat("You are a helpful person", "What is 3 + 3").run_once())
