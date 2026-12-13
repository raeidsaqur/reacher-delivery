import { joints } from "./automata.js";
const el=id=>document.getElementById(id);
const read=async name=>(await fetch("data/"+name+".json")).json();
const check=await read("crosscheck");
const options=(id,items)=>el(id).replaceChildren(...items.map(x=>new Option(x,x)));
options("task",["Sequence4","Sequence3","Sequence2","Sequence1","Switch"]);
options("policy",["oracle","wrong","random_order","reverse","random","clock"]);
options("seed",Array.from({length:12},(_,i)=>i));
el("report").textContent="Verified "+check.episodes+" episodes · "+check.frames+" physics substeps · maximum tip error "+check.error.toExponential(2)+" m";
let timer,panels=[],request=0;
function stop(){clearInterval(timer);timer=null;el("play").textContent="Play";}
function draw(){
  const t=+el("time").value;
  el("step").textContent=t+" / 60";
  for(const {canvas,balls,trace,info,strip} of panels){
    const c=canvas.getContext("2d"),history=trace.slice(0,t*2),frame=history.at(-1);
    const xy=([x,y])=>[300+1250*x,300-1250*y];
    function circle(point,r,color){c.fillStyle=color;c.beginPath();c.arc(...xy(point),r,0,7);c.fill();}
    function line(points,w,color){c.beginPath();points.forEach(p=>c.lineTo(...xy(p)));c.lineWidth=w;c.strokeStyle=color;c.lineCap="round";c.stroke();}
    c.clearRect(0,0,600,600);
    circle([0,0],278,"#eef3f2");
    line(history.map(f=>joints(f)[1]),4,"#8c9fb3");
    for(const [key,p] of Object.entries(balls)){
      circle(p,25,({r:"#c23548",g:"#007b62",b:"#285ca6",y:"#f8c847"})[key]||"#c0cad0");
      if(key.length===1){c.font="bold 24px system-ui";c.textAlign="center";c.fillStyle=key==="y"?"#123":"white";c.fillText(key.toUpperCase(),xy(p)[0],xy(p)[1]+8);}
    }
    const [joint,tip]=joints(frame);
    line([[0,0],joint,tip],13,"#1b3240");
    circle([0,0],13,"#1b3240");circle(joint,8,"white");circle(tip,7,"#ff886b");
    const tape=history.map((f,i)=>(f[5]?"⚡ ":"")+(f[4]?f[4].toUpperCase()+"@"+(1+(i>>1))+" ":"")).join("");
    info.textContent="Touches  "+(tape||"—")+(el("reveal").checked?" · State "+frame[6]:"");
    strip.textContent="Reward "+frame[7];
    strip.style.background="linear-gradient(to right,"+(frame[7]?"#98e2b1":"#e1e9e8")+" "+t/60*100+"%,transparent 0)";
  }
}
async function load(){
  stop();
  const ticket=++request,task=el("task").value,seed=+el("seed").value,key=task+"-"+el("version").value;
  const rows=await read(key);
  if(ticket!==request)return;
  const pair=el("pair");
  pair.disabled=!check.pairs[key].includes(seed);
  if(pair.disabled)pair.checked=false;
  el("policy").disabled=pair.checked;
  el("goal").textContent=task==="Switch"?"R → B → G, or R → Y → G if ⚡ arrives by the second touch.":"RGBY".slice(0,+task.at(-1)).split("").join(" → ");
  const clock=!pair.checked && el("policy").value==="clock";
  el("snippet").textContent='import gymnasium as gym\nimport reacher_delivery\nenv = gym.make("ReacherDelivery/'+key+'"'+(clock?', observe_time=True':'')+')\nobs, info = env.reset(seed='+seed+')';
  el("panels").replaceChildren();
  panels=(pair.checked?["oracle","wrong"]:[el("policy").value]).map(name=>{
    const [,,balls,trace]=rows.find(r=>r[0]===seed&&r[1]===name);
    const card=document.createElement("article");
    card.innerHTML='<h2></h2><canvas width="600" height="600"></canvas><p></p><div></div>';
    el("panels").append(card);
    const [title,canvas,info,strip]=card.children;
    title.textContent=({wrong:"Wrong order",oracle:"Oracle",reverse:"Reverse cycle",random_order:"Random order",random:"Uniform random",clock:"Clock control"})[name];
    return {canvas,info,strip,balls,trace};
  });
  draw();
}
function step(n){el("time").value=+el("time").value+n;draw();if(+el("time").value===60)stop();}
function toggle(){
  if(timer)return stop();
  if(+el("time").value===60)el("time").value=1;
  timer=setInterval(()=>step(1),(matchMedia("(prefers-reduced-motion: reduce)").matches?480:140)/+el("speed").value);
  el("play").textContent="Pause";
}
for(const id of ["task","version","seed","policy","pair"])el(id).onchange=load;
el("reveal").onchange=draw;
el("clock").ontoggle=()=>{if(el("clock").open){el("policy").value="clock";el("pair").checked=false;load();}};
el("time").oninput=()=>{stop();draw();};
el("speed").onchange=()=>{if(timer){stop();toggle();}};
el("back").onclick=()=>{stop();step(-1);};
el("next").onclick=()=>{stop();step(1);};
el("play").onclick=toggle;
document.onkeydown=e=>{
  if(e.target.closest("input,select,button,summary"))return;
  if(["ArrowRight","ArrowLeft"," "].includes(e.key)){e.preventDefault();if(e.key===" ")toggle();else{stop();step(e.key==="ArrowRight"?1:-1);}}
};
await load();
