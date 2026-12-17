import argparse
import base64
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from match import build_references
from recognize import draw_results, format_leva, recognize

PAGE = """<!doctype html>
<html lang="bg">
<head>
<meta charset="utf-8">
<title>Разпознаване на монети</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;margin:0;background:#f2f4f7;color:#1c2430}
header{background:#1f3a5f;color:#fff;padding:14px 24px;font-size:20px}
main{display:flex;gap:24px;padding:24px;flex-wrap:wrap}
.panel{background:#fff;border-radius:8px;padding:16px;box-shadow:0 1px 4px rgba(0,0,0,.15)}
#view{flex:1 1 560px}
#view img{max-width:100%;display:block;margin-top:12px;border-radius:4px}
#side{flex:0 0 320px}
table{width:100%;border-collapse:collapse;margin-top:8px}
td,th{padding:6px 8px;border-bottom:1px solid #e1e5ea;text-align:left;font-size:14px}
.total{font-size:24px;font-weight:600;margin:10px 0}
button,label.btn{background:#1f3a5f;color:#fff;border:0;border-radius:6px;padding:9px 16px;cursor:pointer;font-size:15px}
input[type=file]{display:none}
.unk{color:#b00020}
#drop{border:2px dashed #9aa7b8;border-radius:8px;padding:18px;text-align:center;color:#5b6778}
#drop.over{background:#e8eef7}
.row{display:flex;gap:10px;align-items:center;margin-top:10px;flex-wrap:wrap}
input[type=number]{width:80px;padding:6px}
</style>
</head>
<body>
<header>Разпознаване на монети в обръщение</header>
<main>
<div class="panel" id="view">
<div id="drop">Пуснете снимка тук или изберете файл</div>
<div class="row">
<label class="btn" for="file">Избери снимка</label>
<input type="file" id="file" accept="image/*">
<span>Мащаб (px/mm), празно = автоматично:</span>
<input type="number" id="scale" step="0.1" min="0.5">
</div>
<img id="out" alt="">
</div>
<div class="panel" id="side">
<div class="total" id="total">—</div>
<div id="info"></div>
<table id="tbl"></table>
</div>
</main>
<script>
const file=document.getElementById('file'),drop=document.getElementById('drop');
const out=document.getElementById('out'),tbl=document.getElementById('tbl');
const total=document.getElementById('total'),info=document.getElementById('info');
const scale=document.getElementById('scale');
let lastData=null;
function send(f){
  const r=new FileReader();
  r.onload=()=>{
    lastData=r.result.split(',')[1];
    run();
  };
  r.readAsDataURL(f);
}
function run(){
  if(!lastData)return;
  total.textContent='Обработка...';
  fetch('/recognize',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({image:lastData,px_per_mm:scale.value?parseFloat(scale.value):null})})
  .then(r=>r.json()).then(d=>{
    if(d.error){total.textContent=d.error;tbl.innerHTML='';out.removeAttribute('src');return;}
    out.src='data:image/png;base64,'+d.image;
    total.textContent=d.total;
    info.textContent='Монети: '+d.coins.length+' | мащаб: '+d.scale.toFixed(2)+' px/mm';
    let h='<tr><th>#</th><th>Монета</th><th>Съвп.</th><th>Ъгъл</th></tr>';
    d.coins.forEach((c,i)=>{
      h+='<tr><td>'+(i+1)+'</td><td class="'+(c.known?'':'unk')+'">'+c.name+'</td><td>'+c.inliers+'</td><td>'+(c.known?c.angle.toFixed(1)+'°':'—')+'</td></tr>';
    });
    tbl.innerHTML=h;
  }).catch(e=>{total.textContent='Грешка: '+e;});
}
file.addEventListener('change',()=>{if(file.files[0])send(file.files[0]);});
scale.addEventListener('change',run);
['dragenter','dragover'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.add('over');}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,ev=>{ev.preventDefault();drop.classList.remove('over');}));
drop.addEventListener('drop',ev=>{if(ev.dataTransfer.files[0])send(ev.dataTransfer.files[0]);});
</script>
</body>
</html>
"""


def make_handler(references):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            else:
                self._send(404, b"", "text/plain")

        def do_POST(self):
            if self.path != "/recognize":
                self._send(404, b"", "text/plain")
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length))
                raw = base64.b64decode(payload["image"])
                image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError("Файлът не е валидно изображение")
                height, width = image.shape[:2]
                longest = max(height, width)
                if longest > 1600:
                    f = 1600 / longest
                    image = cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
                results, scale = recognize(image, references, payload.get("px_per_mm"))
                annotated = draw_results(image, results)
                ok, buf = cv2.imencode(".png", annotated)
                total = sum(m.value for _, m in results)
                body = {
                    "image": base64.b64encode(buf.tobytes()).decode("ascii"),
                    "total": format_leva(total),
                    "scale": float(scale),
                    "coins": [
                        {"name": m.name, "value": int(m.value), "inliers": int(m.inliers),
                         "angle": float(m.angle), "known": bool(m.known)}
                        for _, m in results
                    ],
                }
            except Exception as exc:
                body = {"error": str(exc)}
            self._send(200, json.dumps(body).encode("utf-8"), "application/json")

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    references = build_references()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(references))
    url = f"http://127.0.0.1:{args.port}/"
    print(url)
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
