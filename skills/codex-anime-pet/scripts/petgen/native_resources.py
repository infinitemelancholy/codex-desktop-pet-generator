"""Stream approved local resource bytes into one native renderer via CDP."""
from __future__ import annotations

import base64
import json
import mimetypes
import os
from pathlib import Path
from uuid import uuid4

from .windows_paths import open_path


CHUNK_BYTES = 1024 * 1024


class NativeResources:
    """Paths are already checked by RuntimeBridge._resource; URLs match exactly."""

    def __init__(self, paths_by_url: dict[str, Path]):
        self.paths_by_url = dict(paths_by_url)
        token = uuid4().hex
        self.global_name = "__petResourceReader_" + token
        self.binding_name = "__petResourceBinding_" + token
        self.fetch_expression = "globalThis[" + json.dumps(self.global_name) + "].fetch"
        self.transport = None

    def install(self, transport):
        if self.transport is not None:
            raise RuntimeError("Native resource reader is already installed")
        self.transport = transport
        try:
            transport.bind(self.binding_name, self._request)
            transport.evaluate(_READER.replace("GLOBAL_NAME", json.dumps(self.global_name))
                               .replace("BINDING_NAME", json.dumps(self.binding_name))
                               .replace("ALLOWED_URLS", json.dumps(list(self.paths_by_url))))
        except Exception:
            self.close()
            raise
        return self.global_name

    def _push(self, key, kind, **fields):
        packet = {"key": key, "kind": kind, **fields}
        self.transport.evaluate("globalThis[" + json.dumps(self.global_name)
                                + "].receive(" + json.dumps(packet) + ")")

    def _request(self, payload):
        request = json.loads(payload)
        key, url = request["key"], request["url"]
        if not isinstance(key, str) or not isinstance(url, str):
            raise ValueError("Native resource request requires string key and URL")
        try:
            path = self.paths_by_url[url]
            with open_path(path, "rb") as handle:
                size = os.fstat(handle.fileno()).st_size
                mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                self._push(key, "start", size=size, mime=mime)
                while chunk := handle.read(CHUNK_BYTES):
                    self._push(key, "chunk", data=base64.b64encode(chunk).decode("ascii"))
                self._push(key, "end")
        except (OSError, KeyError) as error:
            self._push(key, "error", message=type(error).__name__ + ": " + str(error))

    def close(self):
        transport = self.transport
        if transport is None:
            return
        try:
            transport.evaluate("globalThis[" + json.dumps(self.global_name) + "]?.close();"
                               "delete globalThis[" + json.dumps(self.global_name) + "];"
                               "delete globalThis[" + json.dumps(self.binding_name) + "]")
        finally:
            try:
                transport.command("Runtime.removeBinding", {"name": self.binding_name})
            finally:
                transport.bindings.pop(self.binding_name, None)
                self.transport = None


_READER = r"""(()=>{
const name=GLOBAL_NAME,binding=BINDING_NAME,allowed=new Set(ALLOWED_URLS);
const nativeFetch=globalThis.fetch.bind(globalThis),pending=new Map();
let sequence=0,closed=false;
const reader={
 fetch(input,options){
  if(closed)return Promise.reject(Error('Native resource reader closed'));
  const url=typeof input==='string'?input:input instanceof URL?input.href:input.url;
  if(!allowed.has(url))return nativeFetch(input,options);
  const key=String(++sequence);
  return new Promise((resolve,reject)=>{
   pending.set(key,{resolve,reject,controller:null,size:0,received:0});
   globalThis[binding](JSON.stringify({key,url}));
  });
 },
 receive(packet){
  const state=pending.get(packet.key);
  if(!state)return;
  try{
   if(packet.kind==='start'){
    state.size=packet.size;
    const body=new ReadableStream({start(controller){state.controller=controller;},
     cancel(){pending.delete(packet.key);}});
    state.resolve(new Response(body,{status:200,headers:{'Content-Type':packet.mime,'Content-Length':String(packet.size)}}));
   }else if(packet.kind==='chunk'){
    const raw=atob(packet.data),bytes=new Uint8Array(raw.length);
    for(let i=0;i<raw.length;i++)bytes[i]=raw.charCodeAt(i);
    state.received+=bytes.length;state.controller.enqueue(bytes);
   }else if(packet.kind==='end'){
    if(state.received!==state.size)throw Error('Native resource byte length mismatch');
    state.controller.close();pending.delete(packet.key);
   }else if(packet.kind==='error')throw Error(packet.message);
   else throw Error('Unknown native resource packet: '+packet.kind);
  }catch(error){
   if(state.controller)state.controller.error(error);else state.reject(error);
   pending.delete(packet.key);
  }
 },
 close(){
  closed=true;
  for(const state of pending.values()){
   const error=Error('Native resource reader closed');
   if(state.controller)state.controller.error(error);else state.reject(error);
  }
  pending.clear();
 }
};
globalThis[name]=reader;
return name;
})()"""
