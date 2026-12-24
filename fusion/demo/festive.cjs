// Fixed drawings for the New Year scene. Generated during the page build,
// without random input, so repeated builds stay byte-identical.
const f=n=>String(Math.round(n*10)/10);
// Fir branch lying along x, with short needles leaning toward its tip.
function sprig() {
  const rows=[['#12372f',2.9,33,0],['#1f5a45',2.4,28,2.1],['#3b8560',1.7,21,4.4]];
  let out='<path d="M2 40Q70 34 138 40" stroke="#4b2c25" stroke-width="4"/>';
  rows.forEach(([color,width,length,shift],r)=>{
    let d='';
    for(let i=0;i<24;i++) {
      const x=4+shift+i*5.2, y=40-Math.sin(x/140*Math.PI)*3;
      for(const side of [-1,1]) {
        const wobble=Math.sin(i*2.7+r*1.9+side);
        const angle=.86+wobble*.17, l=length*(1-.25*Math.abs(x/70-1))+wobble*3;
        d+='M'+f(x)+' '+f(y)+'l'+f(Math.cos(angle)*l)+' '+f(side*Math.sin(angle)*l);
      }
    }
    out+='<path d="'+d+'" stroke="'+color+'" stroke-width="'+width+'"/>';
  });
  let snow='';
  for(let i=0;i<8;i++) {
    const x=16+i*14.5, h=20+Math.sin(i*2.3)*6;
    snow+='M'+f(x)+' '+f(40-h)+'q6 -5 12 1';
  }
  return '<symbol id="sprig" viewBox="0 0 160 80"><g fill="none" stroke-linecap="round">'+out+
    '<path d="'+snow+'" stroke="#edf3ff" stroke-width="5"/></g></symbol>';
}
const bauble='<symbol id="bauble" viewBox="0 0 40 74"><path d="M20 0v29" stroke="#d9b56c" stroke-width="1.4"/>'+
  '<path d="M15 28h10v7H15z" fill="#e9bd62"/><circle cx="20" cy="52" r="18" fill="currentColor"/>'+
  '<path d="M4 60a18 18 0 0 0 33-3Q21 68 4 60" fill="#0c123b" opacity=".28"/>'+
  '<path d="M3 48q17 8 34 0" fill="none" stroke="#fff6dc" stroke-width="2.6" opacity=".8"/>'+
  '<path d="M9 45q2-7 8-8" fill="none" stroke="#fff" stroke-width="3.2" stroke-linecap="round" opacity=".75"/></symbol>';
const sag=x=>f(4*x*(1-x)*1000)/1000;
function garland() {
  const place=(x,kind,style,id)=>'<i class="'+kind+'" style="--x:'+f(x*1000)/10+'%;--y:'+sag(x)+style+'"><svg viewBox="'+
    ({sprig:'0 0 160 80',bauble:'0 0 40 74',lantern:'0 0 50 88'})[id]+'"><use href="#'+id+'"/></svg></i>';
  let out='<div class="firs">';
  for(let i=0;i<24;i++) {
    const x=(i+.5)/24;
    out+=place(x,'fir',';--turn:'+f(14*(1-2*x)+Math.sin(i*2.4)*7)+'deg','sprig');
  }
  out+='</div>';
  const colors=['#ffc04d','#3f7bff','#e14a6d','#ffc04d','#e14a6d','#3f7bff'];
  colors.forEach((color,i)=>{
    const x=[.13,.275,.425,.575,.725,.87][i];
    out+=place(x,'ball',';--drop:'+[6,16,2,14,5,11][i]+'px;color:'+color,'bauble');
  });
  [.06,.2,.35,.5,.65,.8,.94].forEach((x,i)=>{
    out+=place(x,'lamp',';--late:-'+f(i*1.7%5)+'s','lantern');
  });
  return out;
}
// Quiet night behind the box: two flat silhouettes and a few stars.
function tree(x,base,h) {
  let d='';
  for(let i=0;i<4;i++) {
    const top=base-h+h*.18*i, low=base-h+h*(.34+.22*i), r=h*(.11+.055*i);
    d+='M'+f(x)+' '+f(top)+'Q'+f(x+r*.35)+' '+f(low-h*.08)+' '+f(x+r)+' '+f(low)+'Q'+f(x)+' '+f(low+h*.035)+' '+f(x-r)+' '+f(low)+
      'Q'+f(x-r*.35)+' '+f(low-h*.08)+' '+f(x)+' '+f(top)+'Z';
  }
  return d;
}
function backdrop() {
  let stars='';
  for(let i=0;i<34;i++) {
    const x=(i*619.7)%1600, y=(i*i*37.3+i*91)%430;
    stars+='<circle cx="'+f(x)+'" cy="'+f(y)+'" r="'+f(1+(i*7%4)*.3)+'"/>';
  }
  const row=(n,base,h,color)=>{
    let d='';
    for(let i=0;i<n;i++) {
      const x=(i+.5)*1600/n+Math.sin(i*4.7+n)*600/n;
      // Lower toward the middle, leaving open sky around the gift.
      d+=tree(x,base,h*(.62+.75*Math.abs(x-800)/800)*(1+Math.sin(i*5.3+n)*.16));
    }
    return '<path fill="'+color+'" d="'+d+'M0 '+(base-14)+'H1600V900H0z"/>';
  };
  return '<g fill="#fff6dd" opacity=".5">'+stars+'</g>'+row(26,650,190,'#303072')+row(17,712,215,'#28296a');
}
module.exports={symbols:sprig()+bauble,garland,backdrop};
