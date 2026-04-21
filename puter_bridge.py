#!/usr/bin/env python3
"""
puter_bridge.py — A local bridge server to allow Puter.js (in the browser) 
to perform ablation experiments on local TraceBench databases.

This avoids the need for API keys by leveraging the user's browser-bound 
Puter session while still providing access to local trace data.
"""

import os
import json
import sqlite3
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs
import sys

# Add project root to path for nerves and descriptions
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import nerves
import descriptions

PORT = 5005
TRACES_DIR = os.path.join(PROJECT_ROOT, "real_app_dbs")

class PuterBridgeHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed_path = urlparse(self.path)
        
        if parsed_path.path == '/traces':
            self._handle_list_traces()
        elif parsed_path.path.startswith('/trace/'):
            # Path format: /trace/<name>/context
            parts = parsed_path.path.split('/')
            if len(parts) >= 4 and parts[3] == 'context':
                self._handle_get_context(parts[2])
            else:
                self.send_error(404, "Invalid trace endpoint")
        elif parsed_path.path == '/schema':
            self._handle_list_tables()
        else:
            self._serve_static(parsed_path.path)

    def do_POST(self):
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length)
        data = json.loads(post_data)

        if self.path == '/sql':
            self._handle_sql(data)
        elif self.path == '/save_result':
            self._handle_save_result(data)
        else:
            self.send_error(404)

    def _handle_list_traces(self):
        db_files = [f.replace(".db", "") for f in os.listdir(TRACES_DIR) if f.endswith(".db")]
        self._send_json({"traces": sorted(db_files)})

    def _handle_get_context(self, trace_name):
        db_path = f"sqlite:///{os.path.join(TRACES_DIR, trace_name + '.db')}"
        nerves.reinit_engine(db_path)
        
        # Get basic header info
        header_info = {}
        try:
            result = nerves.sql_query("SELECT nprocs as ranks, runtime as runtime_seconds FROM header")
            if 'output' in result and result['output']:
                header_info = result['output'][0]
        except:
            pass
            
        self._send_json({
            "trace_name": trace_name,
            "header": header_info,
            "tables": descriptions.list_tables()
        })

    def _handle_list_tables(self):
        tables = descriptions.list_tables()
        self._send_json({"tables": tables})

    def _handle_sql(self, data):
        query = data.get('query')
        trace_name = data.get('trace_name')
        
        if trace_name:
            db_path = f"sqlite:///{os.path.join(TRACES_DIR, trace_name + '.db')}"
            nerves.reinit_engine(db_path)
            
        result = nerves.sql_query(query)
        self._send_json(result)

    def _handle_save_result(self, data):
        trace_name = data.get('trace_name')
        condition = data.get('condition', 'puter_gpt5_nano')
        result_data = data.get('result')
        
        output_dir = os.path.join(PROJECT_ROOT, "experiments", "ablation", "results", condition)
        os.makedirs(output_dir, exist_ok=True)
        
        output_path = os.path.join(output_dir, f"{trace_name}.json")
        with open(output_path, "w") as f:
            json.dump(result_data, f, indent=2, default=str)
        
        self._send_json({"status": "saved", "path": output_path})

    def _send_json(self, data):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def _serve_static(self, path):
        if path == '/' or path == '/index.html':
            file_path = os.path.join(PROJECT_ROOT, 'puter_ablation.html')
        else:
            self.send_error(404)
            return

        if os.path.exists(file_path):
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.end_headers()
            with open(file_path, 'rb') as f:
                self.wfile.write(f.read())
        else:
            self.send_error(404)

def run_server():
    print(f"Starting Puter Bridge on http://localhost:{PORT}")
    print(f"Traces directory: {TRACES_DIR}")
    server = HTTPServer(('0.0.0.0', PORT), PuterBridgeHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()

if __name__ == "__main__":
    run_server()
