// Build the four Chinese paper sheets from the CSV archive, using the bundled Artifact Tool.
// Run a copy beside the runtime's node_modules junction. Arguments: archive directory, preview directory.
import fs from "node:fs/promises";
import path from "node:path";
import assert from "node:assert/strict";
import { Workbook, SpreadsheetFile } from "@oai/artifact-tool";
const [out, scratch]=process.argv.slice(2);
function parse(text) {
  const lines=[];let line=[],s="",quoted=false;
  const append=()=>{line.push(s);s="";};
  for(let i=0;i<text.length;i++){
    const c=text[i];if(c==='"'){if(quoted && text[i+1]==='"'){s+='"';i++}else quoted=!quoted}
    else if(!quoted&&c===",")append();else if(!quoted&&c==="\n"){append();lines.push(line);line=[]}
    else if(c!=="\r"||quoted)s+=c;
  }
  if(s||line.length){append();lines.push(line)}
  const [headers,...rows]=lines;return rows.map(row=>Object.fromEntries(headers.map((h,i)=>{
    const v=row[i]??"";return [h,v===""?null:/^-?\d+(\.\d*)?([eE][+-]?\d+)?$/.test(v)?Number(v):v];
  })));
}
async function table(name){return parse((await fs.readFile(path.join(out,"tables",name),"utf8")).replace(/^\uFEFF/,""))}
const [total,quarter,year,comp,trace]=await Promise.all(["01_scenario_totals.csv","02_quarterly_metrics.csv","03_annual_metrics.csv","04_strategy_comparison.csv","05_adp_training_iterations.csv"].map(table));
const wb=Workbook.create();
const [sm,q,y,t]=["结果总览","季度明细","年度明细","训练记录"].map(n=>wb.worksheets.add(n));
const col=i=>String.fromCharCode(65+i);
const fmt="#,##0.00;[Red](#,##0.00);0.00";const pct="0.00%";const fam="Microsoft YaHei";
const numeric=(s,letter,start,end,format=fmt)=>s.getRange(`${letter}${start}:${letter}${end}`).setNumberFormat(format);
const cell=(s,addr,val)=>s.getRange(addr).values=[[val]];
const formula=(s,addr,f)=>s.getRange(addr).formulas=[["="+f]];
function title(s,heading,sub,cols,rows){
  s.showGridLines=false;
  const all=s.getRangeByIndexes(0,0,rows,cols);
  all.format.font={name:fam,size:10,color:"#243247"};all.format.verticalAlignment="center";all.format.rowHeight=14;
  cell(s,"A2",heading);s.getRange("A2").format.font={name:fam,size:14,bold:true,color:"#17344B"};
  s.getRange("A2").format.rowHeight=23;
  cell(s,"A3",sub);s.getRange("A3").format.font={name:fam,size:10,color:"#466276"};
  s.getRange(`A2:${col(cols-1)}2`).format.borders={bottom:{color:"#A8B8C2",style:"thin"}};
  s.freezePanes.freezeRows(5);
}
function header(s,r,labels){
  const a=s.getRangeByIndexes(r-1,0,1,labels.length);a.values=[labels];
  a.format.fill="#244C69";a.format.font={name:fam,bold:true,size:10,color:"#FFFFFF"};
  a.format.horizontalAlignment="center";a.format.verticalAlignment="center";a.format.rowHeight=14;
}
function widths(s,vals){vals.forEach((v,i)=>s.getRangeByIndexes(0,i,1,1).format.columnWidth=v);}
function place(s,start,vals){s.getRangeByIndexes(start-1,0,vals.length,vals[0].length).values=vals;}
function stripe(s,a,b,w){for(let i=a;i<=b;i+=2){s.getRangeByIndexes(i-1,0,1,w).format.fill="#F2F6F8"}}
const ids=total.map(r=>r.scenario_id);
title(q,"选中策略的季度轨迹","需求和服务量均为代表日计数。现金含提款，净利润已扣租金。",18,41);
header(q,5,["场景 ID","季度","车队（辆）","实际净利润（元）","代表日需求","代表日服务","代表日未服务","本方季末口碑","对手季末口碑","当季提款（元）","期初租金（元）","季末现金（元）","租金预算余量（元）","季末未提额度（元）","成交均价（元/15分钟）","求解状态","阶段代理 Gap","季末未偿本金（元）"]);
place(q,6,quarter.map(r=>["scenario_id","quarter","fleet","actual_profit_yuan","total_demand_representative_day","total_served_representative_day","total_unmet_representative_day","wom_post","wom_o_post","credit_draw_yuan","total_lease_cost_yuan","cash_after_yuan","lease_budget_slack_yuan","remaining_credit_after_yuan","service_weighted_avg_price_yuan_per_15min","status","mip_gap","outstanding_principal_yuan"].map(k=>r[k])));
stripe(q,6,41,18);widths(q,[17,9,14,24,15,15,17,17,17,23,23,23,25,25,29,15,19,25]);
for(const k of "DHIJKLMNOR")numeric(q,k,6,41);numeric(q,"Q",6,41,"0.0000%");
title(y,"三个运营年度的实际结果","每个年度由四个连续季度组成。金额单位为万元。",12,14);
header(y,5,["场景 ID","年度","实际利润（万元）","提款（万元）","租金（万元）","年末车队（辆）","年末本方口碑","年末对手口碑","年末现金（万元）","年末未提额度（万元）","年度服务率","成交均价（元/15分钟）"]);
place(y,6,year.map(r=>[r.scenario_id,r.year,...Array(10).fill(null)]));
for(let i=0;i<year.length;i++){
  const k=6+i, start=6+ids.indexOf(year[i].scenario_id)*12+4*(year[i].year-1),end=start+3;
  const ref=c=>`'季度明细'!${c}${start}:${c}${end}`;
  for(const [target,source] of [["C","D"],["D","J"],["E","K"]])formula(y,target+k,`SUM(${ref(source)})/10000`);
  for(const [target,source] of [["F","C"],["G","H"],["H","I"],["I","L"],["J","N"]])
    formula(y,target+k,`'季度明细'!${source}${end}${["I","J"].includes(target)?"/10000":""}`);
  formula(y,"K"+k,`IFERROR(SUM(${ref("F")})/SUM(${ref("E")}),"n.a.")`);
  formula(y,"L"+k,`IFERROR(SUMPRODUCT(${ref("F")},${ref("O")})/SUM(${ref("F")}),"n.a.")`);
}
stripe(y,6,14,12);widths(y,[17,10,23,21,21,20,20,20,24,28,16,30]);
for(const k of "CDEGHIJL")numeric(y,k,6,14);numeric(y,"K",6,14,pct);
title(t,"ADP 训练的实际利润","每轮均完成 12 季前向求解。贪心取第 0 轮，不参与 ADP 训练。",7,31);
header(t,5,["场景 ID","完整训练轮次","实际总利润（元）","实际总利润（万元）","最终选用","相邻轮次利润变化","距先前最高利润（万元）"]);
place(t,6,trace.map(r=>[r.scenario_id,r.iteration,r.actual_total_profit_yuan,null,r.selected_source==="True"?"是":"",null,null]));
for(let i=0;i<trace.length;i++){const k=6+i;
  formula(t,"D"+k,`C${k}/10000`);if(i>0&&trace[i-1].scenario_id===trace[i].scenario_id)
    formula(t,"F"+k,`IFERROR(ABS(C${k}-C${k-1})/ABS(C${k-1}),"n.a.")`);
  const start=6+trace.findIndex(r=>r.scenario_id===trace[i].scenario_id);formula(t,"G"+k,`(MAX(C${start}:C${k})-C${k})/10000`);
}
stripe(t,6,31,7);widths(t,[18,19,27,28,16,26,32]);for(const k of "CDG")numeric(t,k,6,31);numeric(t,"F",6,31,"0.0000%");
title(sm,"三种部署与定价策略的消融实验","同一批次，信用额度 3000 万元，竞争价 10 元/15分钟，服务反馈阈值 85%。",9,21);
header(sm,5,["策略","场景 ID","实际利润（万元）","服务率","成交均价（元/15分钟）","累计提款（万元）","季末现金（万元）","训练轮数","最终选中轮次"]);
place(sm,6,total.map(r=>[r.label,r.scenario_id,null,null,null,null,null,r.complete_train_count,r.selected_iteration]));
for(let i=0;i<total.length;i++){const k=6+i,start=6+12*i,end=start+11;const r=c=>`'季度明细'!${c}${start}:${c}${end}`;
  formula(sm,"C"+k,`SUM(${r("D")})/10000`);formula(sm,"D"+k,`IFERROR(SUM(${r("F")})/SUM(${r("E")}),"n.a.")`);
  formula(sm,"E"+k,`IFERROR(SUMPRODUCT(${r("F")},${r("O")})/SUM(${r("F")}),"n.a.")`);
  formula(sm,"F"+k,`SUM(${r("J")})/10000`);formula(sm,"G"+k,`'季度明细'!L${end}/10000`);}
stripe(sm,6,8,9);for(const k of "CEFG")numeric(sm,k,6,8);numeric(sm,"D",6,8,pct);
cell(sm,"A10","策略间的差额");sm.getRange("A10").format.font={name:fam,size:10,bold:true,color:"#17344B"};
header(sm,11,["先列策略","后列策略","利润差（万元）","利润相对变化","服务率差（百分点）","提款差（万元）","期末现金差（万元）"]);
place(sm,12,comp.map(r=>[r.from_scenario,r.to_scenario,null,null,null,null,null]));
for(let i=0;i<comp.length;i++){let k=12+i,from=6+ids.indexOf(comp[i].from_scenario),to=6+ids.indexOf(comp[i].to_scenario);
  formula(sm,"C"+k,`C${to}-C${from}`);formula(sm,"D"+k,`IFERROR(C${k}/ABS(C${from}),"n.a.")`);
  for(const c of ["F","G"])formula(sm,c+k,`${c}${to}-${c}${from}`);formula(sm,"E"+k,`(D${to}-D${from})*100`);}
stripe(sm,12,14,7);for(const k of "CEFG")numeric(sm,k,12,14);numeric(sm,"D",12,14,pct);
cell(sm,"A16","三种策略均启用真实市场口碑反馈。BASE 是单条车队曲线加下一季需求口碑项，ADP_CURVE 仅含单条曲线。");
cell(sm,"A17","差额按后列策略减先列策略。服务率按服务量除以平台需求量，成交均价按实际服务量加权。");
cell(sm,"A18","贪心直接使用本机 BASE 的完整初始轨迹。两项 ADP 各训练 13 轮，再选取实际利润最高的完整策略。");
cell(sm,"A19","三种策略均保存完整价格、OD 需求及车辆流。本实验未搜索固定车队。");
cell(sm,"A20","本机 BASE 仅用于本机主策略和消融对照。外机三项敏感性分析使用外机同批 BASE。");
widths(sm,[40,18,24,20,29,24,25,16,20]);
wb.recalculate();
const near=(actual,expected)=>assert.ok(Math.abs(actual-expected)<1e-5,`${actual} != ${expected}`);
for(let i=0;i<3;i++){near(sm.getRange("C"+(6+i)).values[0][0],total[i].actual_total_profit_yuan/10000);near(sm.getRange("E"+(6+i)).values[0][0],total[i].service_flow_weighted_avg_price)}
for(let i=0;i<9;i++)near(y.getRange("C"+(6+i)).values[0][0],year[i].actual_profit_yuan/10000);
for(let i=0;i<3;i++)near(sm.getRange("C"+(12+i)).values[0][0],comp[i].actual_profit_difference_yuan/10000);
const old=q.getRange("D6").values[0][0];cell(q,"D6",old+10000);wb.recalculate();
near(sm.getRange("C6").values[0][0],total[0].actual_total_profit_yuan/10000+1);
near(y.getRange("C6").values[0][0],year[0].actual_profit_yuan/10000+1);
cell(q,"D6",old);wb.recalculate();
const scan=await wb.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:15},summary:"formula check"});
console.log(scan.ndjson);
const exportFile=await SpreadsheetFile.exportXlsx(wb);await exportFile.save(path.join(out,"paper_tables.xlsx"));
for(const [idx,ws,range] of [[1,sm,"A1:I20"],[2,q,"A1:I12"],[3,y,"A1:L14"],[4,t,"A1:G14"]]){
  const pic=await wb.render({sheetName:ws.name,range,scale:1,format:"png"});
  await fs.writeFile(path.join(scratch,`preview_${idx}.png`),new Uint8Array(await pic.arrayBuffer()));
}
