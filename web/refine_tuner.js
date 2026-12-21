// Split viewer adapted from Crafty Flat Field 82f2d59. See docs/FLAT_FIELD_LICENSE.txt.
import { api } from "../../scripts/api.js"

const sheet = document.createElement("link")
sheet.rel = "stylesheet"
sheet.href = new URL("./refine_tuner.css", import.meta.url).href
document.head.append(sheet)

const clamp = (v,lo,hi) => Math.max(lo,Math.min(v,hi))
function el(parent,tag,cls,text) {
  const e=document.createElement(tag)
  if(cls)e.className=cls
  if(text!=null)e.textContent=text
  parent.append(e)
  return e
}
function button(parent,text,action,cls="") {
  const b=el(parent,"button",cls,text)
  b.type="button"
  b.onclick=action
  return b
}
function choose(parent,options,action) {
  const bs=options.map(v=>button(parent,v,()=>action(v)))
  return v=>bs.forEach((b,i)=>b.setAttribute("aria-pressed",String(options[i]===v)))
}
function decode(data) {
  const im=new Image()
  im.src="data:image/png;base64,"+data
  return im.decode().then(()=>im)
}
function view(root,meta) {
  const box=el(root,"div","ff-view")
  const tools=el(box,"div","ff-tools")
  let mode="Split",split=.5,zoom=1,offset=[0,0],before,after,difference,holding=false,drag=null
  const setMode=choose(el(tools,"div","ff-group"),["Split","Original","Corrected","Changes ×6"],v=>{
    mode=v
    setMode(v)
    paint()
  })
  setMode(mode)
  const magnify=el(tools,"div","ff-group")
  const reset=button(magnify,"Fit",()=>scale(1))
  const minus=button(magnify,"−",()=>scale(zoom/1.5))
  const percent=button(magnify,"100%",()=>scale(1/fit))
  percent.title="One image pixel per screen pixel at standard display scaling"
  const plus=button(magnify,"+",()=>scale(zoom*1.5))
  const surface=el(box,"div","ff-surface")
  const canvas=el(surface,"canvas","ff-canvas")
  canvas.setAttribute("aria-label","Preview. Drag the split to compare. Zoom and drag to pan.")
  const ctx=canvas.getContext("2d")
  const handle=el(surface,"div","ff-handle")
  el(handle,"span",null,"‹  ›")
  const left=el(surface,"span","ff-before","Original")
  const right=el(surface,"span","ff-after","Corrected")
  const loading=el(surface,"span","ff-wait","Loading sample…")
  const bar=el(box,"div","ff-status")
  const msg=el(bar,"span","ff-message","Preparing the source…")
  el(bar,"span","ff-keys","Hold Space for original  ·  Double-click to zoom")
  let fit=1,W,H,x,y,w,h
  function scale(z,px=W/2,py=H/2) {
    const next=clamp(z,Math.min(1,1/fit),Math.max(12,1/fit))
    offset=[(offset[0]-px+W/2)*next/zoom+px-W/2,(offset[1]-py+H/2)*next/zoom+py-H/2]
    zoom=next
    paint()
  }
  function paint(){
    W=surface.clientWidth;H=surface.clientHeight
    if(!W||!H)return
    const dpr=window.devicePixelRatio||1
    if(canvas.width!==Math.round(W*dpr)||canvas.height!==Math.round(H*dpr)){
      canvas.width=Math.round(W*dpr);canvas.height=Math.round(H*dpr)
    }
    fit=Math.min(W/meta.width,H/meta.height)
    w=meta.width*fit*zoom;h=meta.height*fit*zoom
    const dx=Math.max(0,(w-W)/2),dy=Math.max(0,(h-H)/2)
    offset=[clamp(offset[0],-dx,dx),clamp(offset[1],-dy,dy)]
    x=(W-w)/2+offset[0];y=(H-h)/2+offset[1]
    const splitMode=mode==="Split"&&!holding
    const divider=Math.max(0,x)+Math.min(w,W)*split
    handle.hidden=!splitMode
    handle.style.left=divider+"px"
    handle.style.top=Math.max(0,y)+"px"
    handle.style.height=Math.min(H,h)+"px"
    left.hidden=!holding&&mode!=="Original"&&(!splitMode||split<.22)
    right.hidden=holding||mode==="Original"||(splitMode&&split>.75)
    right.textContent=mode==="Changes ×6"?"Absolute change ×6":"Corrected"
    reset.setAttribute("aria-pressed",String(zoom===1))
    minus.disabled=zoom<=Math.min(1,1/fit);plus.disabled=zoom>=Math.max(12,1/fit)
    percent.textContent=Math.round(100*zoom*fit)+"%"
    percent.title="Click to view at 100%"
    surface.style.cursor=zoom>1?"grab":splitMode?"ew-resize":"zoom-in"
    if(!before||!after)return
    ctx.setTransform(dpr,0,0,dpr,0,0)
    ctx.clearRect(0,0,W,H)
    ctx.imageSmoothingEnabled=zoom*fit<2
    const target=holding||mode==="Original"?before:mode==="Changes ×6"?difference:after
    ctx.drawImage(target,x,y,w,h)
    if(splitMode){
      ctx.save()
      ctx.beginPath();ctx.rect(0,0,divider,H);ctx.clip()
      ctx.drawImage(before,x,y,w,h)
      ctx.restore()
    }
  }
  function pointer(e){
    const r=surface.getBoundingClientRect()
    return [e.clientX-r.left,e.clientY-r.top]
  }
  surface.onpointerdown=e=>{
    if(e.button!==0)return
    const [px,py]=pointer(e)
    const cut=mode==="Split"&&(zoom===1||Math.abs(px-parseFloat(handle.style.left))<21)
    drag={cut,px,py,offset}
    surface.setPointerCapture(e.pointerId)
    if(cut)surface.onpointermove(e)
  }
  surface.onpointermove=e=>{
    if(!drag)return
    const [px,py]=pointer(e)
    if(drag.cut)split=clamp((px-Math.max(0,x))/Math.min(w,W),.015,.985)
    else offset=[drag.offset[0]+px-drag.px,drag.offset[1]+py-drag.py]
    paint()
  }
  surface.onlostpointercapture=()=>drag=null
  surface.ondblclick=e=>scale(zoom>1?1:2.5,...pointer(e))
  surface.onwheel=e=>{e.preventDefault();scale(zoom*Math.exp(-e.deltaY*.003),...pointer(e))}
  const observer=new ResizeObserver(paint)
  observer.observe(surface)
  return {
    msg,box,
    hold(on){holding=on;paint()},
    busy(on){loading.hidden=!on;loading.textContent=before?"Updating…":"Loading sample…"},
    show(a,b,d){before=a;after=b;difference=d;paint()},
    close(){observer.disconnect()}
  }
}

export function openRefineTuner(node,meta) {
  document.querySelector("dialog.crafty-refine-tuner")?.close()
  const dialog=el(document.body,"dialog","crafty-refine-tuner")
  dialog.setAttribute("aria-label","Refine · Flat field")
  const top=el(dialog,"header")
  el(top,"b","ff-mark","///  CRAFTY")
  el(top,"h2",null,"Refine · Flat field")
  const isClip=meta.fps>0
  el(top,"span","ff-format",meta.width+" × "+meta.height+"   ·   "+(isClip?Number(meta.fps.toFixed(2))+" fps":meta.count>1?"Image batch":"Still image"))
  button(top,"×",()=>dialog.close(),"ff-close").setAttribute("aria-label","Close tuner")
  const main=el(dialog,"div","ff-main")
  const viewer=view(main,meta)
  const rail=el(main,"div","ff-rail")
  const bottom=el(dialog,"footer")
  const status=el(bottom,"span",null,"Use settings, then Run to process "+(isClip?"the whole clip.":"the source."))
  button(bottom,"Cancel",()=>dialog.close())
  const use=button(bottom,"Use settings  →",commit,"ff-mainbutton")

  const widget = key => node.widgets.find(w=>w.name===key)
  const defaults = {mode:meta.modes[0],strength:0.35,blur_radius:48,detail_preserve:0.35,
                    notch_width:1.5,notch_depth:0.85,fine_mesh:false}
  const fields = {mode:"flat_field_mode",strength:"flat_field_strength",blur_radius:"flat_field_radius",
                  detail_preserve:"flat_field_detail_preserve",notch_width:"flat_field_notch_width",
                  notch_depth:"flat_field_notch_depth",fine_mesh:"flat_field_fine_mesh"}
  const state = {...defaults}
  for(const [key,name] of Object.entries(fields)) state[key]=widget(name)?.value??defaults[key]
  let index=0,version=0,busy=false,timer,again=false,controller,original=null,shown=-1,alive=true
  const group=el(rail,"div","ff-row")
  el(group,"h3",null,"Repair · Float32")
  button(group,"Reset",()=>{Object.assign(state,defaults);refresh();schedule(0)},"ff-reset")
  const profiles=el(rail,"div","ff-profiles")
  const labels=["Guided","Fine weave","Hybrid"]
  const selected=choose(profiles,labels,label=>{
    state.mode=meta.modes[labels.indexOf(label)]
    refresh()
    schedule(0)
  })
  const weave=el(rail,"div","ff-row")
  button(weave,"Strong weave",()=>{
    Object.assign(state,{mode:meta.modes[1],strength:1.15,notch_width:2.25,notch_depth:0.95,
                         detail_preserve:0.10,fine_mesh:true})
    refresh()
    schedule(0)
  },"ff-reset").title="Try a wider notch and less detail recovery on stubborn fine mesh."
  const band=button(weave,"",()=>{
    state.fine_mesh=!state.fine_mesh
    refresh()
    schedule(0)
  },"ff-reset")
  band.title="Switch the spacing range to match the repeating pattern."
  const help=el(rail,"p","ff-hint")
  const sliders={}
  for(const [key,label,min,max,step,note] of [
    ["strength","Strength",0,2,0.05,"Start at 0.35. Weave depth × strength stops at 1. Then try a wider notch."],
    ["notch_width","Notch width",0.5,4,0.05,"Widen for uneven lines. Reduce width if text or fabric softens."],
    ["notch_depth","Notch depth",0,1,0.05,"How much of the detected pattern to remove. Zero skips weave repair."],
    ["blur_radius","Radius",16,160,8,"Higher values target broader shading. Watch for changes to intentional lighting."],
    ["detail_preserve","Keep detail",0,1,0.05,"Restore edges after weave removal. Too much may bring back the pattern."]
  ]){
    const row=el(rail,"label","ff-slider")
    row.title=note
    const line=el(row,"span","ff-row")
    el(line,"span",null,label)
    const value=el(line,"output")
    const input=el(row,"input")
    input.type="range"; input.min=min; input.max=max; input.step=step
    input.setAttribute("aria-label",label)
    input.oninput=()=>{state[key]=Number(input.value);refresh();schedule()}
    input.ondblclick=()=>{state[key]=defaults[key];refresh();schedule()}
    input.onfocus=()=>help.textContent=note
    input.onblur=()=>refresh()
    sliders[key]={row,sync(){
      input.value=state[key]
      input.style.setProperty("--fill",(state[key]-min)/(max-min)*100+"%")
      value.textContent=key==="blur_radius"?state[key]+" px":Number(state[key]).toFixed(2)
    }}
  }
  const analysis=el(rail,"section","ff-analysis")
  const found=el(analysis,"strong")
  el(analysis,"span",null,"Measured across all "+meta.count+" frames. This preview shows Flat Field alone, before the other stages.")
  el(rail,"p","ff-hint","Check lettering at 100%. If you recognise faces in Changes ×6, reduce strength. Double-click a slider to reset it.")
  function refresh(){
    const mode=meta.modes.indexOf(state.mode)
    selected(labels[mode])
    for(const item of Object.values(sliders))item.sync()
    sliders.blur_radius.row.hidden=mode===1
    for(const key of ["detail_preserve","notch_width","notch_depth"])sliders[key].row.hidden=mode===0
    band.hidden=mode===0
    band.textContent=state.fine_mesh?"Fine · 3–24 px":"Wide · 4–48 px"
    if(document.activeElement?.tagName!=="INPUT")help.textContent=[
      "Even out fixed shading. Keep natural shadows and highlights.",
      "Suppress repeating diagonal lines. Check fences and fine text.",
      "Combine shading and weave repair. Check skin and lettering."
    ][mode]
    const peaks=state.fine_mesh?meta.fine_peaks:meta.peaks
    found.textContent=mode===0?"Guided shading":peaks?peaks+" peaks · "+Math.round(100*Math.min(1,state.strength*state.notch_depth))+"% centre depth":"No strong weave detected. Try the other range."
  }
  const count=meta.indices.length
  let timeline
  if(count>1){
    const scrub=el(viewer.box,"div","ff-scrub")
    const frame=el(scrub,"strong")
    const steps=el(scrub,"div","ff-steps")
    const keys=meta.indices.map((n,i)=>{
      const b=button(steps,String(n+1),()=>timeline(i))
      b.title=(isClip?"Frame ":"Image ")+(n+1)
      return b
    })
    const ts=el(scrub,"span")
    timeline=i=>{
      index=clamp(i,0,count-1)
      keys.forEach((b,j)=>b.setAttribute("aria-pressed",String(index===j)))
      const n=meta.indices[index]
      frame.textContent=(isClip?"Frame ":"Image ")+(n+1)+" / "+meta.count
      ts.textContent=isClip?(n/meta.fps).toFixed(2)+" s":"Sample"
      schedule(0)
    }
  }
  function schedule(delay=100){
    version++
    use.disabled=true
    clearTimeout(timer)
    viewer.busy(true)
    timer=setTimeout(request,delay)
  }
  async function request(){
    if(!alive)return
    if(busy){again=true;return}
    const current=version,i=index,need=shown!==index
    controller=new AbortController()
    busy=true;again=false
    try {
      const response=await api.fetchApi("/crafty_showrunner/refine/preview",{
        method:"POST",headers:{"Content-Type":"application/json","X-Crafty-Tuner":"1"},
        signal:controller.signal,
        body:JSON.stringify({ticket:meta.ticket,index:i,settings:state,original:need})
      })
      if(!response.ok)throw Error((await response.text()).slice(0,220))
      const result=await response.json()
      if(current!==version||!alive)return

      const [a,b,d]=await Promise.all([need?decode(result.before):original,decode(result.after),decode(result.difference)])
      if(current!==version||!alive)return
      original=a;shown=i
      viewer.show(a,b,d)
      viewer.msg.textContent="CPU preview  ·  Mean change "+(result.delta*100).toFixed(3)+"%  ·  "+result.ms+" ms"
      viewer.msg.classList.remove("ff-error")
      use.disabled=false
    }catch(e){
      if(current===version&&alive){
        viewer.msg.classList.add("ff-error")
        viewer.msg.textContent=e.message
      }
    }finally{
      busy=false
      if(current===version)viewer.busy(false)
      if(again&&alive){clearTimeout(timer);request()}
    }
  }
  function commit(){
    if(use.disabled)return
    const graph=node.graph
    if(!graph){dialog.close();return}

    const values={enable_flat_field:true}
    for(const [key,name] of Object.entries(fields))values[name]=state[key]
    const linked=Object.keys(values).find(k=>node.inputs?.some(i=>i.name===k&&i.link!=null)||!widget(k))
    if(linked){status.textContent="Edit the linked "+linked+" control upstream first.";return}
    graph.beforeChange?.(node)
    try{
      for(const [k,v] of Object.entries(values)){
        const w=widget(k)
        if(w.value!==v){w.value=v;w.callback?.(v)}
      }
    }finally{graph.afterChange?.(node)}
    node._craftySyncRefineDeskUI?.()
    node.setDirtyCanvas(true,true)
    dialog.close()
  }
  function release(){viewer.hold(false)}
  dialog.onkeydown=e=>{
    e.stopPropagation()
    if(e.key==="Escape"){dialog.close();return}
    if(e.code==="Space"){e.preventDefault();viewer.hold(true)}
    if(timeline&&e.target.tagName!=="INPUT"&&["ArrowLeft","ArrowRight"].includes(e.key)){
      e.preventDefault();timeline(index+(e.key==="ArrowLeft"?-1:1))
    }
  }
  dialog.onkeyup=e=>{e.stopPropagation();if(e.code==="Space")release()}
  window.addEventListener("blur",release)
  dialog.onclose=()=>{
    alive=false
    controller?.abort()
    clearTimeout(timer)
    viewer.close()
    window.removeEventListener("blur",release)
    dialog.remove()
  }
  dialog.showModal()
  refresh()
  if(timeline)timeline(0);else schedule(0)
}
