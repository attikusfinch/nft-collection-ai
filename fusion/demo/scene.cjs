// Ambient motion only. The page is complete without any of it.
const motion=matchMedia('(prefers-reduced-motion: reduce)');
const calm=()=>motion.matches;
function snow(canvas) {
  const c=canvas.getContext('2d');
  let flakes=[],w=0,h=0,frame=0,last=0;
  const flake=y=>{
    const depth=Math.random();
    return {x:Math.random()*w,y,r:.8+depth*2.2,v:14+depth*30,a:.35+depth*.5,p:Math.random()*7};
  };
  function paint(time) {
    const step=Math.min(.05,(time-last)/1000);
    last=time;
    c.clearRect(0,0,w,h);
    c.fillStyle='#f3f7ff';
    for(const s of flakes) {
      if(!calm()) {
        s.y+=s.v*step;
        s.x+=Math.sin(time/1700+s.p)*s.r*5*step;
        if(s.y>h+4)Object.assign(s,flake(-4));
      }
      c.globalAlpha=s.a;
      c.beginPath();
      c.arc(s.x,s.y,s.r,0,7);
      c.fill();
    }
    frame=calm()||document.hidden?0:requestAnimationFrame(paint);
  }
  const start=()=>{if(!frame){last=performance.now();paint(last);}};
  new ResizeObserver(()=>{
    const scale=Math.min(2,devicePixelRatio||1),width=canvas.clientWidth,height=canvas.clientHeight;
    if(width===w&&height===h)return;
    const fresh=width!==w;
    w=width;h=height;
    canvas.width=w*scale;canvas.height=h*scale;
    c.setTransform(scale,0,0,scale,0,0);
    if(fresh)flakes=Array.from({length:Math.min(110,Math.round(w*h/6500))},()=>flake(Math.random()*h));
    cancelAnimationFrame(frame);frame=0;start();
  }).observe(canvas);
  document.addEventListener('visibilitychange',start);
  motion.addEventListener('change',start);
}
// The kitten in the box looks at the pointer.
function watch(box,pupils) {
  addEventListener('pointermove',e=>{
    if(calm())return;
    const r=box.getBoundingClientRect();
    const x=e.clientX-r.left-r.width/2,y=e.clientY-r.top-r.height*.42,d=Math.hypot(x,y)||1,k=Math.min(1,d/160);
    pupils.style.transform='translate('+(x/d*k*5).toFixed(1)+'px,'+(y/d*k*4).toFixed(1)+'px)';
  },{passive:true});
}
module.exports={snow,watch,calm};
