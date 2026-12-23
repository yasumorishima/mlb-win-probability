const fs=require('fs'),{chromium}=require('playwright');
const s=fs.readFileSync('dl/gf.js','utf8');
const m=s.match(/Kj=\{([^}]+)\}/)[1].split(',').map(x=>x.split(':'));
function grab(n){ // function NAME(e){...} balanced, skipping strings
  let i=s.indexOf(`function ${n}(`); if(i<0){i=s.search(new RegExp(`[ ,;]${n.replace(/[\\^$.*+?()[\]{}|]/g,'\\$&')}=`));return null}
  let j=s.indexOf('{',s.indexOf(')',i)),d=0,q=null; const st=i;
  for(;j<s.length;j++){const c=s[j]; if(q){if(c==='\\'){j++;continue} if(c===q)q=null;continue} if(c==='`'||c==='"'||c==="'"){q=c;continue} if(c==='{')d++; if(c==='}'){d--; if(!d)return s.slice(st,j+1)}} }
(async()=>{const b=await chromium.launch(),p=await b.newPage({viewport:{width:1500,height:1500}});let html='';
 for(const [id,n] of m){const f=grab(n); if(!f){console.log(id,n,'no fn');continue}
  const X=[...new Set(f.match(/fileName:([A-Za-z_$]+)/g)||[])].map(x=>x.slice(9));
  const out=await p.evaluate(([f,n,X])=>{const esc=k=>({strokeWidth:'stroke-width',className:'class',strokeMiterlimit:'stroke-miterlimit',strokeLinecap:'stroke-linecap',strokeLinejoin:'stroke-linejoin',fillRule:'fill-rule',clipRule:'clip-rule',xlinkHref:'href'}[k]||k);
   const h=(t,q)=>{const {children:c,dangerouslySetInnerHTML:d,...a}=q||{};const kids=x=>x==null||x===false?'':Array.isArray(x)?x.map(kids).join(''):String(x);if(typeof t!=='string')return kids(c);return `<${t} ${Object.entries(a).map(([k,v])=>`${esc(k)}="${typeof v==='object'?Object.entries(v).map(([a,b])=>a.replace(/[A-Z]/g,z=>'-'+z.toLowerCase())+':'+b).join(';'):v}"`).join(' ')}>${kids(c)}${d?d.__html:''}</${t}>`};
   try{return Function('U','R',...X,`${f};return ${n}(R)`)({jsxDEV:h,jsx:h,jsxs:h,Fragment:null},{width:500,height:500},...X.map(()=>''))}catch(e){return 'ERR '+e.message}},[f,n,X]);
  if(out.startsWith('ERR'))console.log(id,out,f.slice(0,200)); else {fs.writeFileSync(`svg/${id}.svg`,out);html+=`<div style="display:inline-block;width:245px;margin:2px;font:12px sans-serif">${id}<br>${out}</div>`}
 }
 fs.writeFileSync('all.html','<style>svg{width:240px;height:240px;background:#ddd}</style>'+html);await p.setContent('<style>svg{width:240px;height:240px;background:#ddd}</style>'+html);await p.screenshot({path:'all.png',fullPage:true});await b.close()})();
