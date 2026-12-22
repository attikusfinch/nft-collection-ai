const fs=require("node:fs"),path=require("node:path");
const root=path.resolve(__dirname,'..');
for(const [pkg,name,style] of [['@fontsource-variable/nunito','nunito','wght'],['@fontsource-variable/caveat','caveat','wght'],['@fontsource/dela-gothic-one','dela-gothic-one','400']]){
 const base=path.join(root,'node_modules',pkg);
 for(const lang of ['latin','cyrillic']) fs.copyFileSync(path.join(base,'files',name+'-'+lang+'-'+style+'-normal.woff2'),path.join(root,'docs/assets',name+'-'+lang+'.woff2'));
 fs.copyFileSync(path.join(base,'LICENSE'),path.join(root,'docs/assets',name+'-LICENSE.txt'));
}
const ui=path.join(root,'node_modules/@tonconnect/ui');
fs.copyFileSync(path.join(ui,'LICENSE'),path.join(root,'docs/assets/tonconnect-LICENSE.txt'));
fs.writeFileSync(path.join(root,'docs/assets/tonconnect.js'),fs.readFileSync(path.join(ui,'dist/tonconnect-ui.min.js'),'utf8').replace(/\/\/# sourceMappingURL=tonconnect-ui.min.js.map\s*$/,''));
