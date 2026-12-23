const fs=require('fs'),{chromium}=require('playwright');(async()=>{const b=await chromium.launch(),p=await b.newPage();const R={};
for(const f of fs.readdirSync('svg')){const id=+f.slice(0,-4);await p.setContent(fs.readFileSync('svg/'+f,'utf8'));
 R[id]=await p.evaluate(()=>{const s=document.querySelector('svg'),vb=s.viewBox.baseVal,k=vb.width/500;const field=[...s.querySelectorAll('g')].find(g=>/^field/i.test(g.id));const out=[];
  s.querySelectorAll('path,polygon,polyline,rect,circle,ellipse,line').forEach(e=>{const g=[];let n=e;while(n&&n!==s){if(n.id)g.push(n.id);n=n.parentElement}
   if(/compass|distances|grid|numbers/i.test(g.join()))return;let L;try{L=e.getTotalLength()}catch{return}if(!L)return;const sm=s.getScreenCTM().inverse(),m=sm.multiply(e.getScreenCTM());const N=Math.max(8,Math.min(700,Math.ceil(L*2)));const P=[];for(let i=0;i<=N;i++){const q=e.getPointAtLength(L*i/N).matrixTransform(m);P.push([q.x,q.y])}
   out.push({g:g.join('/'),t:e.tagName,n:(e.getAttribute('d')||'').split(/m/i).length-1,fill:getComputedStyle(e).fill,P})});return out});}
fs.writeFileSync('outline.json',JSON.stringify(R));await b.close()})();
