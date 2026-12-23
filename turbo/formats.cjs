// Resolve both the independent scalar renderer and its pinned full-edition digest.
function format({webp,jpeg,gif}){
  return jpeg?'JPEG':webp?'WebP':gif?'GIF':'PNG';
}
function imageId({webp,jpeg,gif,student,delta,jpeg32}){
  if(jpeg32)return 'jpeg32Images';
  if(jpeg)return 'jpegImages';
  if(delta)return 'deltaWebp';
  return (student?'student':'original')+(webp?'Webp':gif?'Gif':'Png');
}
function expected({webp,jpeg,gif,student,delta,jpeg32}){
  if(jpeg32)return require('./jpeg32/model.cjs').oracle;
  if(jpeg)return require('./jpeg/model.cjs').oracle;
  if(delta)return require('./delta/model.cjs').oracle;
  if(webp)return (theme,seed)=>require('./webp.cjs').oracle(theme,seed,student);
  if(gif)return require('./student/gif.cjs').oracle;
  return student?require('./student/model.cjs').oracle:require('./edition.cjs').oracle;
}
module.exports={format,imageId,expected};
