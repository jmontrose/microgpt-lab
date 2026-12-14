const $=id=>document.getElementById(id);
const fmt=(x,n=3)=>Number(x).toFixed(n);
const num=x=>Number(x).toLocaleString('en-US');
const vec=x=>'['+x.map(v=>fmt(v,2)).join(', ')+']';
const rect=(x,y,w,h,cls='neutral',rx=5)=>'<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+rx+'" class="'+cls+'"/>';
const txt=(x,y,s,cls='',anchor='middle')=>'<text x="'+x+'" y="'+y+'" class="'+cls+'" text-anchor="'+anchor+'">'+s+'</text>';
const line=(x,y,X,Y,cls='wire')=>'<path d="M'+x+' '+y+' L'+X+' '+Y+'" class="'+cls+'"/>';
function bind(ids,draw){for(const id of ids)$(id).addEventListener('input',draw);draw();}
function bars(rows){return rows.map(r=>'<div class="barrow"><span>'+r[0]+'</span><div class="bar '+(r[3]||'k')+'"><span style="width:'+Math.max(0,Math.min(100,r[1]))+'%"></span></div><span class="num">'+r[2]+'</span></div>').join('');}
function range(id,label,min,max,value,step=1){return '<label class="control" for="'+id+'"><span>'+label+'</span><input id="'+id+'" type="range" min="'+min+'" max="'+max+'" step="'+step+'" value="'+value+'"><output id="'+id+'Out" for="'+id+'">'+value+'</output></label>';}
