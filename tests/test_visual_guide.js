// Optional smoke test; the HTML itself requires no Node.js or packages.
// Run: node tests/test_visual_guide.js
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const root = path.join(__dirname, '..', 'docs', 'visual-guide');
const read = p => fs.readFileSync(path.join(root,p),'utf8');
const math = require(path.join(root,'math.js'));
const close = (a,b) => assert.ok(Math.abs(a-b)<1e-10);
assert.equal(math.parameters(16,1,16,27),4192);
assert.equal(math.parameters(8,1,16,47),1648);
assert.equal(math.cacheBytes(32768,94,4,128,2),6308233216);
assert.equal(math.cacheBytes(32768,36,8,64,2,128,18),1212678144);
assert.equal(math.cacheBytes(32,1,4,4,2),2048);
assert.equal(math.moeCounts(16,8,2).stored,16512);
assert.equal(math.moeCounts(16,8,2).active,4224);
const q=[.8,.2,-.3,.6], k=[.9,.4,-.2,.5];
close(math.dot(math.rope(q,3),math.rope(k,1)),math.dot(math.rope(q,103),math.rope(k,101)));
assert.deepEqual(math.attention([0,0],[[1,0],[0,1]],[[2,0],[0,4]]).output,[1,2]);
close(math.softmax([1000,1001,1002]).reduce((a,b)=>a+b,0),1);

let total=0;
for (const name of fs.readdirSync(root).filter(p=>p.endsWith('.html')).sort()) {
  const html=read(name), nodes={}, options={};
  for (const m of html.matchAll(/<([a-z][\w-]*)\b([^>]*\bid="([^"]+)"[^>]*)>/gi)) {
    const [,tag,attrs,id]=m;
    assert.ok(!nodes[id],name+': duplicate id '+id);
    const attr=n=>attrs.match(new RegExp('\\b'+n+'="([^"]*)"'))?.[1];
    let value=attr('value')??'';
    if(tag==='select'){
      const source=html.slice(m.index+m[0].length).split('</select>')[0];
      const choices=[...source.matchAll(/<option value="([^"]+)"([^>]*)>/g)];
      value=(choices.find(x=>x[2].includes('selected'))??choices[0])[1];
      options[id]=choices.map(x=>x[1]);
    }
    nodes[id]={value,min:attr('min'),max:attr('max'),events:{},textContent:'',innerHTML:'',
      addEventListener(e,fn){this.events[e]=fn;},setAttribute(n,v){this[n]=v;}};
  }
  const document={getElementById(id){assert.ok(nodes[id],name+': missing element '+id);return nodes[id];}};
  const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m=>m[1]);
  if(scripts.length)new Function('document',read('math.js')+'\n'+read('ui.js')+'\n'+scripts.join('\n'))(document);
  const finite=()=>{for(const [id,n] of Object.entries(nodes))
    assert.ok(!/(?:NaN|undefined|Infinity)/.test(n.textContent+n.innerHTML),name+': invalid display '+id);};
  finite();
  if(name==='02-heads-cache.html')assert.equal(nodes.memory.textContent,'5.88 GiB');
  if(name==='03-microgpt.html')assert.equal(nodes.loss.textContent,'0.5447');
  if(name==='06-structure.html')assert.equal(nodes.answer.textContent,'2');
  if(name==='07-scaling.html')assert.equal(nodes.params.textContent,'212,992');
  let updates=0;
  for(const [id,node] of Object.entries(nodes)){
    if(node.events.input)for(const v of options[id]??[node.min,node.max]){
      node.value=v;node.events.input();finite();updates++;
    }
    if(node.events.click){node.events.click();finite();updates++;}
  }
  if(name==='06-structure.html')assert.equal(nodes.answer.textContent,'5');
  for(const m of html.matchAll(/(?:href|src)="([^"]+)"/g)){
    const link=m[1];
    if(!link.includes(':')&&!link.startsWith('#'))assert.ok(fs.existsSync(path.resolve(root,link)),name+': broken local link '+link);
  }
  total+=updates;
  console.log(name+': '+updates+' control updates passed');
}
console.log('10 numerical checks and '+total+' control updates passed. No browser layout test.');
