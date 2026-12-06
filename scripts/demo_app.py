"""Local demo: upload a SAR patch, see the classifier's prediction.

    uv sync --extra cpu --extra backend
    uv run python scripts/demo_app.py --model <run folder>/best_model.pt
    # then open http://127.0.0.1:8000

Runs only on this computer (127.0.0.1). The browser sends the image as base64
JSON; the server decodes it with Pillow, applies the same preprocessing as
validation/testing and returns the class and probabilities. Nothing is stored.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import io
import json
import sys
from pathlib import Path

MAX_IMAGE_BYTES = 25 * 1024 * 1024

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SAR Oil Spill Classifier</title>
<style>
:root{--bg:#0f172a;--card:#111c33;--fg:#e2e8f0;--muted:#94a3b8;--oil:#f97316;--ok:#22c55e;--line:#1e293b}
*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:980px;margin:0 auto;padding:28px 16px}h1{margin:0 0 4px;font-size:1.6rem}
.sub{color:var(--muted);margin:0 0 20px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media(max-width:760px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px}
.drop{border:2px dashed #334155;border-radius:12px;padding:26px;text-align:center;cursor:pointer;color:var(--muted)}
.drop:hover{border-color:#64748b}img{max-width:100%;border-radius:10px;display:block;margin:12px auto 0;filter:grayscale(1)}
.label{font-size:2rem;font-weight:700;margin:6px 0}.oil{color:var(--oil)}.no_oil{color:var(--ok)}
.bar{height:12px;background:#1e293b;border-radius:6px;overflow:hidden;margin:4px 0 12px}
.bar>div{height:100%}.row{display:flex;justify-content:space-between;color:var(--muted);font-size:.92rem}
.note{margin-top:18px;padding:12px 14px;border-left:4px solid #eab308;background:#1c1917;color:#fde68a;border-radius:6px;font-size:.92rem}
.meta{color:var(--muted);font-size:.85rem;margin-top:10px}button{background:#2563eb;color:#fff;border:0;border-radius:8px;padding:10px 16px;font-size:1rem;cursor:pointer;margin-top:12px}
button:disabled{opacity:.5;cursor:default}
</style></head><body><main>
<h1>SAR Oil Spill Candidate Classifier</h1>
<p class="sub">Sentinel-1 SAR patch &rarr; ResNet-50 &rarr; <b>oil</b> vs. <b>no_oil</b> (look-alike / clean sea). Trained on DARTIS.</p>
<div class="grid">
 <div class="card"><label class="drop" id="drop">Click or drop a SAR patch (JPG/PNG/TIFF)<input type="file" id="file" accept="image/*,.tif,.tiff" hidden></label>
  <img id="preview" alt="" hidden><button id="go" disabled>Classify</button></div>
 <div class="card" id="result"><p class="sub">The prediction appears here.</p></div>
</div>
<div class="note"><b>Academic demonstration.</b> The output is a model classification of an image patch,
not a confirmed real-world oil spill. Confirmation requires expert interpretation and other evidence.</div>
<p class="meta" id="model"></p>
</main><script>
const f=document.getElementById('file'),go=document.getElementById('go'),pv=document.getElementById('preview'),res=document.getElementById('result');
let data=null;
fetch('info').then(r=>r.json()).then(m=>{document.getElementById('model').textContent=
 `Model: ResNet-50 (${m.pretrained_weights} start), input ${m.image_size}x${m.image_size}${m.tta?', test-time augmentation (8 views)':''}, best validation epoch ${m.epoch}, validation macro F1 ${m.val_macro_f1!=null?m.val_macro_f1.toFixed(3):'n/a'}.`});
function load(file){if(!file)return;const r=new FileReader();r.onload=()=>{data=r.result;pv.src=data;pv.hidden=false;go.disabled=false;res.innerHTML='<p class="sub">Ready.</p>'};r.readAsDataURL(file)}
f.onchange=()=>load(f.files[0]);
const d=document.getElementById('drop');d.ondragover=e=>e.preventDefault();d.ondrop=e=>{e.preventDefault();load(e.dataTransfer.files[0])};
go.onclick=async()=>{go.disabled=true;res.innerHTML='<p class="sub">Running the model&hellip;</p>';
 try{const r=await fetch('predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:data.split(',')[1]})});
  const j=await r.json();if(!r.ok)throw new Error(j.detail||r.statusText);
  const rows=Object.entries(j.probabilities).map(([k,v])=>`<div class="row"><span>${k}</span><span>${(100*v).toFixed(1)}%</span></div>
   <div class="bar"><div style="width:${100*v}%;background:var(--${k==='oil'?'oil':'ok'})"></div></div>`).join('');
  res.innerHTML=`<div class="sub">Predicted class</div><div class="label ${j.predicted_class}">${j.predicted_class}</div>
   <div class="sub">Confidence ${(100*j.confidence).toFixed(1)}%</div>${rows}`;
 }catch(e){res.innerHTML='<p style="color:#f87171">Error: '+e.message+'</p>'}finally{go.disabled=false}};
</script></body></html>"""


def build_app(model_path: Path, device: str | None = None, tta: bool = False):
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from PIL import Image, UnidentifiedImageError

    from oilspill.inference.classifier import load_classifier, predict_image

    model, meta, dev = load_classifier(model_path, device)
    app = FastAPI(title="SAR oil spill classifier demo")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    @app.get("/info")
    def info() -> dict:
        return {**{k: meta.get(k) for k in ("pretrained_weights", "image_size", "epoch", "val_macro_f1", "classes")},
                "tta": tta}

    @app.post("/predict")
    def predict(payload: dict = Body(...)) -> dict:
        b64 = payload.get("image")
        if not isinstance(b64, str) or len(b64) > MAX_IMAGE_BYTES * 4 // 3 + 4:
            raise HTTPException(400, "send {'image': <base64>} up to 25 MB")
        try:
            raw = base64.b64decode(b64, validate=True)
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
                result = predict_image(model, meta, dev, im, tta=tta)
        except (binascii.Error, UnidentifiedImageError, OSError, ValueError) as e:
            raise HTTPException(400, f"cannot read image: {type(e).__name__}") from None
        return result

    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device")
    ap.add_argument("--tta", action="store_true", help="average over 8 flipped/rotated views")
    a = ap.parse_args(argv)
    import uvicorn

    app = build_app(a.model, a.device, a.tta)
    print(json.dumps({"model": str(a.model), "url": f"http://127.0.0.1:{a.port}"}))
    uvicorn.run(app, host="127.0.0.1", port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
