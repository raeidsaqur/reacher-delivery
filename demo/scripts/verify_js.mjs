import {readFileSync, writeFileSync} from "node:fs";
import {createHash} from "node:crypto";
import assert from "node:assert/strict";
import {advance,joints} from "../js/automata.js";
const dir=process.argv[2]+"/";
const manifest=JSON.parse(readFileSync(dir+"MANIFEST.json"));
const pairs={};
let error=0, episodes=0, frames=0;
for (const [file,hash] of Object.entries(manifest.files)) {
  const bytes=readFileSync(dir+file);
  assert.equal(createHash("sha256").update(bytes).digest("hex"),hash);
  const rows=JSON.parse(bytes), task=file.split("-")[0], accept=task==="Switch"?5:+task.at(-1);
  const key=file.slice(0,-5);
  pairs[key]=[];
  const refs=new Map();
  for(const [seed,policy,balls,trace] of rows) {
    let u=0, tape="";
    assert.equal(trace.length,120);
    for (const [i,f] of trace.entries()) {
      const [,,x,y,onsets,s,q,r]=f;
      const [,tip]=joints(f);
      error=Math.max(error,Math.hypot(x/1e6-tip[0],y/1e6-tip[1]));
      u=advance(task,u,onsets,s);
      assert.equal(u,q);
      assert.equal(r,Number(i===119 && u===accept));
      tape+=onsets.replace(/d[0-3]/g,"");
      frames++;
    }
    if(policy==="oracle" && u===accept) refs.set(seed,{balls,tape});
    const ref=refs.get(seed);
    const sorted=s=>[...s].sort().join("");
    if(policy==="wrong" && ref && u!==accept && tape!==ref.tape && sorted(tape)===sorted(ref.tape)) {
      assert.deepEqual(balls,ref.balls);
      pairs[key].push(seed);
    }
    episodes++;
  }
}
assert.equal(episodes,720);
assert.ok(error<1e-6);
assert.ok(pairs["Sequence4-v1"].length);
const result={episodes,frames,error,pairs};
writeFileSync(dir+"crosscheck.json",JSON.stringify(result)+"\n");
console.log(result);
