"""Local demo website: classify many SAR patches at once and mark where the model saw oil.

    uv sync --extra cpu --extra backend
    uv run python scripts/demo_app.py --model <run folder>/best_model.pt
    # then open http://127.0.0.1:8000

* Upload single images, many images, or whole folders (button or drag & drop).
* Every image is classified as ``oil`` or ``no_oil`` and listed in its group.
* For images classified as oil, a Grad-CAM heatmap shows where the evidence
  for oil was found, with a rectangle around the hottest region (see
  ``oilspill.inference.gradcam``: model attention, not a measured outline).
* Results can be downloaded as a CSV, or as a ZIP of the original files
  sorted into ``oil/`` and ``no_oil/`` folders (built in the browser).

Runs only on this computer (127.0.0.1). Images go to the local server one at
a time as base64 JSON and are not stored.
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
PREVIEW_SIDE = 512

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SAR Oil Spill Classifier</title>
<style>
:root{--bg:#0b1220;--card:#111a2e;--card2:#0f172a;--fg:#e2e8f0;--muted:#94a3b8;--line:#1f2a44;--oil:#f97316;--ok:#22c55e;--acc:#3b82f6}
*{box-sizing:border-box}body{margin:0;font:15px/1.5 system-ui,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:1200px;margin:0 auto;padding:24px 16px 48px}h1{margin:0 0 2px;font-size:1.55rem}h2{font-size:1.1rem;margin:0}
.sub{color:var(--muted);margin:0}.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}
.drop{border:2px dashed #334155;border-radius:12px;padding:22px;text-align:center;color:var(--muted);margin-top:14px}
.drop.over{border-color:var(--acc);background:#0f1d3a}.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
button,.btn{background:var(--acc);color:#fff;border:0;border-radius:8px;padding:9px 14px;font-size:.95rem;cursor:pointer}
button.sec{background:#1e293b;color:var(--fg)}button:disabled{opacity:.45;cursor:default}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:16px 0}
@media(max-width:700px){.stats{grid-template-columns:repeat(2,1fr)}}
.stat{background:var(--card2);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.stat b{display:block;font-size:1.5rem}.stat span{color:var(--muted);font-size:.85rem}
.bar{height:8px;background:#1e293b;border-radius:6px;overflow:hidden;margin-top:12px}.bar>div{height:100%;background:var(--acc);width:0}
.tabs{display:flex;gap:6px;margin:18px 0 10px;flex-wrap:wrap}.tab{background:#1e293b;color:var(--fg);border-radius:20px;padding:6px 14px}
.tab.on{background:var(--fg);color:#0b1220}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px}
.item{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow:hidden;cursor:pointer}
.item img{width:100%;aspect-ratio:1;object-fit:cover;display:block;background:#000}
.meta{padding:8px 10px}.name{font-size:.82rem;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.lab{font-weight:700}.lab.oil{color:var(--oil)}.lab.no_oil{color:var(--ok)}.lab.err{color:#f87171}
.note{margin-top:18px;padding:12px 14px;border-left:4px solid #eab308;background:#1c1917;color:#fde68a;border-radius:6px;font-size:.9rem}
.small{color:var(--muted);font-size:.82rem}.modal{position:fixed;inset:0;background:rgba(0,0,0,.8);display:none;align-items:center;justify-content:center;padding:16px;z-index:9}
.modal.on{display:flex}.mbox{background:var(--card);border-radius:14px;max-width:980px;width:100%;max-height:95vh;overflow:auto;padding:16px}
.mgrid{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media(max-width:700px){.mgrid{grid-template-columns:1fr}}
.mgrid img{width:100%;border-radius:8px;background:#000}.legend{display:flex;align-items:center;gap:8px;font-size:.82rem;color:var(--muted)}
.ramp{height:10px;width:140px;border-radius:5px;background:linear-gradient(90deg,#00008f,#0000ff,#00ffff,#ffff00,#ff0000,#800000)}
</style></head><body><main>
<h1>SAR Oil Spill Candidate Classifier</h1>
<p class="sub">Sentinel-1 SAR patches &rarr; ResNet-50 &rarr; <b>oil</b> / <b>no_oil</b>, with a Grad-CAM map of where the model saw oil.</p>
<div class="card" style="margin-top:16px">
 <div class="row">
  <label class="btn">Choose images<input id="files" type="file" multiple accept=".jpg,.jpeg,.png,.tif,.tiff,.bmp" hidden></label>
  <label class="btn">Choose a folder<input id="folder" type="file" webkitdirectory multiple hidden></label>
  <button class="sec" id="clear">Clear</button>
  <span class="small" id="model"></span>
 </div>
 <div class="drop" id="drop">&hellip;or drag images or folders here (JPG, PNG, TIFF, BMP)</div>
 <div class="bar"><div id="prog"></div></div>
 <div class="stats">
  <div class="stat"><b id="sTotal">0</b><span>images processed</span></div>
  <div class="stat"><b id="sOil" style="color:var(--oil)">0</b><span>oil detected</span></div>
  <div class="stat"><b id="sNo" style="color:var(--ok)">0</b><span>no oil</span></div>
  <div class="stat"><b id="sErr">0</b><span>could not be read</span></div>
 </div>
 <div class="row"><button id="csv" disabled>Download results (CSV)</button>
  <button id="zip" disabled>Download sorted ZIP (oil / no_oil folders)</button>
  <span class="small" id="status"></span></div>
</div>
<div class="tabs"><button class="tab on" data-f="oil">Oil detected</button><button class="tab" data-f="no_oil">No oil</button>
 <button class="tab" data-f="err">Errors</button><button class="tab" data-f="all">All</button></div>
<div class="grid" id="grid"></div>
<div class="note"><b>Academic demonstration.</b> Each result is a model classification of an image patch, not a confirmed
 real-world oil spill. The heatmap and yellow boxes show where the model found evidence for oil (Grad-CAM); they are
 not measured outlines of slicks and often miss part of the oil. Confirmation needs expert interpretation and other evidence.</div>
</main>
<div class="modal" id="modal"><div class="mbox">
 <div class="row" style="justify-content:space-between"><div><h2 id="mTitle"></h2><div class="small" id="mSub"></div></div>
 <button class="sec" id="mClose">Close</button></div>
 <div class="mgrid" style="margin-top:12px"><div><div class="small">Original</div><img id="mOrig" alt=""></div>
 <div><div class="small">Where the model saw oil</div><img id="mOver" alt=""><div class="legend" id="mLeg"><span>low</span><div class="ramp"></div><span>high</span><span>&nbsp;yellow boxes = hot regions (thickest = hottest)</span></div></div></div>
</div></div>
<script>
const EXT=/\.(jpe?g|png|tiff?|bmp)$/i, results=[], queue=[]; let active=0, done=0, total=0, filter='oil';
const $=id=>document.getElementById(id);
fetch('info').then(r=>r.json()).then(m=>{$('model').textContent=`Model: ResNet-50, ${m.image_size}px, best validation epoch ${m.epoch}`});
function add(files){for(const f of files){if(!EXT.test(f.name))continue;const path=f.webkitRelativePath||f._path||f.name;queue.push({file:f,path});total++}
 update();pump()}
$('files').onchange=e=>{add(e.target.files);e.target.value=''};$('folder').onchange=e=>{add(e.target.files);e.target.value=''};
const drop=$('drop');drop.ondragover=e=>{e.preventDefault();drop.classList.add('over')};drop.ondragleave=()=>drop.classList.remove('over');
drop.ondrop=async e=>{e.preventDefault();drop.classList.remove('over');const out=[];
 const walk=(entry,prefix)=>new Promise(res=>{if(entry.isFile){entry.file(f=>{f._path=prefix+f.name;out.push(f);res()},()=>res())}
  else if(entry.isDirectory){const rd=entry.createReader(),all=[];const read=()=>rd.readEntries(async es=>{if(!es.length){for(const c of all)await walk(c,prefix+entry.name+'/');res()}else{all.push(...es);read()}},()=>res());read()}else res()});
 const items=[...e.dataTransfer.items].map(i=>i.webkitGetAsEntry&&i.webkitGetAsEntry()).filter(Boolean);
 if(items.length){for(const it of items)await walk(it,'')}else out.push(...e.dataTransfer.files);add(out)};
function b64(file){return new Promise((res,rej)=>{const r=new FileReader();r.onload=()=>res(r.result.split(',')[1]);r.onerror=rej;r.readAsDataURL(file)})}
async function pump(){while(active<2&&queue.length){const job=queue.shift();active++;run(job).finally(()=>{active--;done++;update();pump()})}}
async function run(job){const rec={path:job.path,file:job.file};try{
  const r=await fetch('analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({image:await b64(job.file)})});
  const j=await r.json();if(!r.ok)throw new Error(j.detail||r.statusText);Object.assign(rec,j)}catch(e){rec.predicted_class='err';rec.error=e.message}
 results.push(rec);render(rec)}
function update(){const c=k=>results.filter(r=>r.predicted_class===k).length;$('sTotal').textContent=done;$('sOil').textContent=c('oil');
 $('sNo').textContent=c('no_oil');$('sErr').textContent=c('err');$('prog').style.width=total?(100*done/total)+'%':'0';
 $('status').textContent=total&&done<total?`processing ${done+1} of ${total}...`:(total?`done: ${done} image(s)`:'');
 $('csv').disabled=$('zip').disabled=!(done&&done===total)}
function card(rec){const d=document.createElement('div');d.className='item';d.dataset.c=rec.predicted_class;
 const img=document.createElement('img');img.src=rec.predicted_class==='err'?'':'data:image/png;base64,'+(rec.overlay_png||rec.preview_png);
 const m=document.createElement('div');m.className='meta';const l=document.createElement('div');l.className='lab '+rec.predicted_class;
 l.textContent=rec.predicted_class==='err'?'error':`${rec.predicted_class}  ${(100*rec.confidence).toFixed(1)}%`;
 const n=document.createElement('div');n.className='name';n.textContent=rec.path;n.title=rec.path;m.append(l,n);
 if(rec.error){const e=document.createElement('div');e.className='small';e.textContent=rec.error;m.append(e)}d.append(img,m);
 d.onclick=()=>rec.predicted_class!=='err'&&openModal(rec);return d}
function render(rec){const d=card(rec);d.style.display=(filter==='all'||filter===rec.predicted_class)?'':'none';$('grid').append(d)}
document.querySelectorAll('.tab').forEach(t=>t.onclick=()=>{document.querySelectorAll('.tab').forEach(x=>x.classList.remove('on'));t.classList.add('on');
 filter=t.dataset.f;document.querySelectorAll('.item').forEach(d=>d.style.display=(filter==='all'||filter===d.dataset.c)?'':'none')});
function openModal(r){$('mTitle').textContent=`${r.predicted_class} (${(100*r.confidence).toFixed(1)}%)`;
 $('mSub').textContent=`${r.path} | P(oil) ${(100*r.probabilities.oil).toFixed(1)}% | ${r.width}x${r.height}px`+(r.regions&&r.regions.length?` | ${r.regions.length} marked region(s)`:'');
 $('mOrig').src='data:image/png;base64,'+r.preview_png;$('mOver').src='data:image/png;base64,'+(r.overlay_png||r.preview_png);
 $('mLeg').style.visibility=r.overlay_png?'visible':'hidden';$('modal').classList.add('on')}
$('mClose').onclick=()=>$('modal').classList.remove('on');$('modal').onclick=e=>{if(e.target.id==='modal')$('modal').classList.remove('on')};
$('clear').onclick=()=>{if(active||queue.length)return;results.length=0;done=total=0;$('grid').innerHTML='';update()};
function csvText(){const q=s=>'"'+String(s).replace(/"/g,'""')+'"';const rows=[['file','predicted_class','confidence','p_oil','p_no_oil','marked_regions_xmin_ymin_xmax_ymax','error']];
 for(const r of results){rows.push([r.path,r.predicted_class==='err'?'':r.predicted_class,r.confidence??'',r.probabilities?.oil??'',r.probabilities?.no_oil??'',(r.regions||[]).map(b=>b.join(' ')).join('; '),r.error||''])}
 return rows.map(x=>x.map(q).join(',')).join('\r\n')+'\r\n'}
function save(blob,name){const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000)}
$('csv').onclick=()=>save(new Blob([csvText()],{type:'text/csv'}),'oil_spill_results.csv');
const CRC=(()=>{const t=new Uint32Array(256);for(let n=0;n<256;n++){let c=n;for(let k=0;k<8;k++)c=c&1?0xEDB88320^(c>>>1):c>>>1;t[n]=c>>>0}return t})();
function crc32(b){let c=0xFFFFFFFF;for(let i=0;i<b.length;i++)c=CRC[(c^b[i])&255]^(c>>>8);return(c^0xFFFFFFFF)>>>0}
async function makeZip(entries){const enc=new TextEncoder(),parts=[],central=[];let off=0;
 for(const e of entries){const name=enc.encode(e.name),data=e.data,crc=crc32(data),h=new DataView(new ArrayBuffer(30));
  h.setUint32(0,0x04034b50,true);h.setUint16(4,20,true);h.setUint16(6,0x0800,true);h.setUint16(8,0,true);h.setUint16(10,0,true);h.setUint16(12,33,true);
  h.setUint32(14,crc,true);h.setUint32(18,data.length,true);h.setUint32(22,data.length,true);h.setUint16(26,name.length,true);h.setUint16(28,0,true);
  parts.push(h,name,data);const c=new DataView(new ArrayBuffer(46));c.setUint32(0,0x02014b50,true);c.setUint16(4,20,true);c.setUint16(6,20,true);
  c.setUint16(8,0x0800,true);c.setUint16(10,0,true);c.setUint16(12,0,true);c.setUint16(14,33,true);c.setUint32(16,crc,true);c.setUint32(20,data.length,true);
  c.setUint32(24,data.length,true);c.setUint16(28,name.length,true);c.setUint32(42,off,true);central.push(c,name);off+=30+name.length+data.length}
 const size=central.reduce((s,p)=>s+p.byteLength,0),end=new DataView(new ArrayBuffer(22));end.setUint32(0,0x06054b50,true);
 end.setUint16(8,entries.length,true);end.setUint16(10,entries.length,true);end.setUint32(12,size,true);end.setUint32(16,off,true);
 return new Blob([...parts,...central,end],{type:'application/zip'})}
$('zip').onclick=async()=>{$('zip').disabled=true;$('status').textContent='building ZIP...';const entries=[],used=new Set();
 for(const r of results){const dir=r.predicted_class==='err'?'unreadable':r.predicted_class;let name=`${dir}/${r.path}`;
  for(let k=2;used.has(name);k++)name=`${dir}/${r.path.replace(/(\.[^.]*)?$/,`_${k}$1`)}`;used.add(name);
  entries.push({name,data:new Uint8Array(await r.file.arrayBuffer())});
  if(r.overlay_png){const bin=atob(r.overlay_png),u=new Uint8Array(bin.length);for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);
   entries.push({name:`heatmaps/${r.path.replace(/\.[^.]*$/,'')}_heatmap.png`,data:u})}}
 entries.push({name:'results.csv',data:new TextEncoder().encode(csvText())});
 save(await makeZip(entries),'oil_spill_sorted.zip');$('status').textContent=`ZIP ready: ${results.length} image(s)`;$('zip').disabled=false};
</script></body></html>"""


def _png_b64(arr_or_img) -> str:
    from PIL import Image

    img = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    img = img.copy()
    img.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def analyze(model, meta, device, raw: bytes) -> dict:
    """Classify one encoded image; add a Grad-CAM overlay if it is classified as oil."""
    from PIL import Image

    from oilspill.inference.gradcam import explain_image, overlay

    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        res = explain_image(model, meta, device, im)
    probs = res["probabilities"]
    cls = max(probs, key=probs.get)
    h, w = res["gray"].shape
    out = {
        "predicted_class": cls,
        "confidence": probs[cls],
        "probabilities": probs,
        "width": w,
        "height": h,
        "preview_png": _png_b64(res["gray"]),
        "overlay_png": None,
        "regions": [],
    }
    if cls == "oil":
        out["regions"] = [g["box"] for g in res["regions"]]
        out["overlay_png"] = _png_b64(overlay(res["gray"], res["cam"], out["regions"]))
    return out


def build_app(model_path: Path, device: str | None = None):
    from fastapi import Body, FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from PIL import UnidentifiedImageError

    from oilspill.inference.classifier import load_classifier

    model, meta, dev = load_classifier(model_path, device)
    app = FastAPI(title="SAR oil spill classifier demo")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE

    @app.get("/info")
    def info() -> dict:
        return {
            k: meta.get(k)
            for k in ("pretrained_weights", "image_size", "epoch", "val_macro_f1", "classes")
        }

    @app.post("/analyze")
    def analyze_endpoint(payload: dict = Body(...)) -> dict:
        b64 = payload.get("image")
        if not isinstance(b64, str) or len(b64) > MAX_IMAGE_BYTES * 4 // 3 + 4:
            raise HTTPException(400, "send {'image': <base64>} up to 25 MB")
        try:
            return analyze(model, meta, dev, base64.b64decode(b64, validate=True))
        except (binascii.Error, UnidentifiedImageError, OSError, ValueError) as e:
            raise HTTPException(400, f"cannot read image: {type(e).__name__}") from None

    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device")
    a = ap.parse_args(argv)
    import uvicorn

    app = build_app(a.model, a.device)
    print(json.dumps({"model": str(a.model), "url": f"http://127.0.0.1:{a.port}"}))
    uvicorn.run(app, host="127.0.0.1", port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
