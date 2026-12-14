function dot(a,b){if(a.length!==b.length)throw Error('dimension mismatch');return a.reduce((s,x,i)=>s+x*b[i],0);}

function softmax(xs){const m=Math.max(...xs),e=xs.map(x=>Math.exp(x-m)),s=e.reduce((a,b)=>a+b,0);return e.map(x=>x/s);}

function attention(q,keys,values){const scores=keys.map(k=>dot(q,k)/Math.sqrt(q.length)),weights=softmax(scores);return {scores,weights,output:values[0].map((_,j)=>values.reduce((s,v,i)=>s+weights[i]*v[j],0))};}

function rope(v,p,base=10000){if(v.length%2)throw Error('even dimension required');const a=[];for(let i=0;i<v.length;i+=2){const t=p*base**(-i/v.length),c=Math.cos(t),s=Math.sin(t);a.push(v[i]*c-v[i+1]*s,v[i]*s+v[i+1]*c)}return a;}

function cacheBytes(tokens,layers,kv,dim,bytes,window=0,localLayers=0){return 2*kv*dim*bytes*((layers-localLayers)*tokens+localLayers*Math.min(tokens,window));}

function parameters(width,layers,context,vocab,absolute=true,untied=true){return 12*layers*width*width+(absolute?context*width:0)+(untied?2:1)*vocab*width;}

function moeCounts(width,experts,top,shared=0){const one=8*width*width;return {stored:(experts+shared)*one+experts*width,active:(top+shared)*one+experts*width};}

function formatBytes(n){return n>=2**30?(n/2**30).toFixed(2)+' GiB':n>=2**20?(n/2**20).toFixed(2)+' MiB':n>=1024?(n/1024).toFixed(2)+' KiB':n+' B';}

if (typeof module !== 'undefined') module.exports = {dot,softmax,attention,rope,cacheBytes,parameters,moeCounts,formatBytes};
