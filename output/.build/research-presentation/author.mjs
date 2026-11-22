const C={bg:"#f7f6f2",ink:"#163943",muted:"#52676d",dna:"#51768f",km:"#197a80",vq:"#c98a49"};
function text(s,content,x,y,w,h,size=24,bold=false,color=C.ink){
 const t=s.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{fill:"none",width:0}});
 t.text=content;t.text.style={fontFamily:"Arial",fontSize:size,bold,color};
 return t;
}
function slide(p,title,notes){
 const s=p.slides.add();s.background.fill=C.bg;
 text(s,title,64,44,1152,86,42,true);
 s.speakerNotes.text=notes;
 return s;
}
function body(s,content,y=156,h=435,size=29){return text(s,content,68,y,1130,h,size);}
function foot(s,content){text(s,content,68,644,1130,54,18,false,C.muted);}
function table(s,values,cols,y=154,height=402,font=24){
 const t=s.tables.add({rows:values.length,columns:values[0].length,left:68,top:y,width:1144,height,columnWidths:cols,values});
 t.borders.assign({fill:"#d7dfde",width:.5});
 for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
  const q=t.getCell(r,c);q.fill=r===0?C.ink:(r%2===0?"#e9efed":C.bg);
  q.text.style={fontFamily:"Arial",fontSize:font,color:r===0?"#ffffff":C.ink,bold:r===0};
 }
 return t;
}
function chart(s,categories,series,x=68,y=160,w=1144,h=420,type="bar",max=100,min=0){
 const c=s.charts.add(type,{position:{left:x,top:y,width:w,height:h},categories,series,
  hasLegend:series.length>1,legend:{position:"bottom",textStyle:{typeface:"Arial",fontSize:21}},
  chartFill:C.bg,plotAreaFill:C.bg,barOptions:{direction:"column",grouping:"clustered",gapWidth:100},
  xAxis:{textStyle:{typeface:"Arial",fontSize:21}},
  yAxis:{minimumScale:min,maximumScale:max,numberFormatCode:"0",textStyle:{typeface:"Arial",fontSize:19},majorGridlines:{fill:"#d7dfde",width:.5}},
  dataLabels:{showValue:type==="bar",position:"outEnd",numberFormatCode:"0.00",textStyle:{typeface:"Arial",fontSize:23}}});
 return c;
}
const src="Local metrics and split manifests in /home/radal/Turkey. ";
const gb="https://pmc.ncbi.nlm.nih.gov/articles/PMC10150520/ ";
const paper="https://arxiv.org/html/2306.15794#A2.SS1 ";
export async function buildBatch({presentation:p,input}){
 const n=p.slides.items.length;
 for(const k of input.slides){
 let s;
 switch(k){
 case 2:
 s=slide(p,"Three input methods",src+"Annotation embeddings are added to pretrained DNA embeddings in Cohn and Human Regulatory. Legacy SCREEN and ClinVar use their tokenized backbone pipeline. The classifiers differ across task families.");
 table(s,[["Method","Input","Annotation representation"],["HyenaDNA","DNA sequence","DNA baseline"],["Hyena + k-means","DNA and CADD features","A learned embedding for each cluster ID"],["Hyena + VQ-VAE","DNA and CADD features","A learned embedding for each quantized code"]],[280,370,494],170,315,27);
 body(s,"Four codebooks per tokenizer, one for each reference base\n256 codes per base in the completed comparisons",525,95,27);
 break;
 case 3:
 s=slide(p,"Datasets and supervised split sizes",src+"Counts are unique examples, not repeated epochs. ClinVar release 2026-10-04. SCREEN Registry V4. "+gb);
 table(s,[["Dataset","Classes","Training","Validation","Test"],["ClinVar SNVs","2","1,240,507","146,689","143,761"],["SCREEN cCREs","8","2,133,485","117,372","97,951"],["Cohn enhancers","2","18,758","2,085","6,948"],["Ensembl enhancers","2","111,485","12,387","30,970"],["Human Regulatory","3","208,214","23,134","57,713"]],[310,130,235,235,234],150,420,25);
 foot(s,"The three input methods share the same downstream splits within each comparison.");
 break;
 case 4:
 s=slide(p,"ClinVar contains labeled genetic variants",src+"Dataset preparation source hyena-dna/prepare_full_clinvar.py. Pinned NCBI ClinVar GRCh38 VCF 2026-10-04, minimum one review star, qualifying biallelic SNVs. Native record layout on slide is illustrative, not an extracted patient record. Dataset schema ref_forward_sequence, alt_forward_sequence, chromosome, position, label, ref, alt, clinvar_id, review_status. Source https://www.ncbi.nlm.nih.gov/clinvar/");
 table(s,[["Stored field","Record layout"],["Variant","Chromosome, position, reference allele, alternate allele"],["Sequence input","2,048-base reference window and alternate window"],["Target","Benign / likely benign or pathogenic / likely pathogenic"],["Provenance","ClinVar ID and review status"]],[330,814],158,316,27);
 text(s,"Illustrative sequence pair",68,503,700,40,24,true);
 text(s,"Reference     … A C T [ A ] G T C …\nAlternate     … A C T [ G ] G T C …",68,552,1110,76,28,false);
 foot(s,"One changed base per retained SNV. Neural and random-forest heads use the same variant splits.");
 break;
 case 5:
 s=slide(p,"SCREEN contains eight regulatory classes",src+"SCREEN Registry V4 GRCh38 BED. Actual class counts from screen_checkpoints/base_only/run_4255376_0/split_manifest.json. Source https://screen.encodeproject.org . Illustrative record layout. Fixed 512-base windows centered on valid intervals.");
 table(s,[["Class","Meaning","Test examples"],["PLS","Promoter-like signature","1,792"],["pELS","Proximal enhancer-like signature","9,711"],["dELS","Distal enhancer-like signature","64,486"],["CA-CTCF","Accessibility and CTCF","4,892"],["CA-H3K4me3","Accessibility and H3K4me3","3,072"],["CA-TF","Accessibility and TF signal","911"],["CA","Chromatin accessibility","9,616"],["TF","Transcription-factor signal","3,471"]],[200,660,284],145,454,22);
 foot(s,"Each record combines a genomic interval and a class label. The model reads a 512-base DNA window.");
 break;
 case 6:
 s=slide(p,"Enhancer benchmarks contain DNA and binary labels",gb+src+"Cohn sequence length 500 bp, adapted from Cohn et al. Ensembl positives from FANTOM5 via Ensembl with length-matched genomic negatives. Record layouts illustrative. Label mapping negative 0 and positive 1 in our Cohn/Ensembl loaders.");
 table(s,[["Property","Cohn","Ensembl"],["Question","Enhancer versus background","Enhancer versus background"],["DNA length","500 bases","Variable; median 269 bases"],["Stored columns","seq, label","seq, label"],["Positive source","Cohn enhancer benchmark","FANTOM5 enhancers via Ensembl"],["Total examples","27,791","154,842"]],[250,447,447],155,360,25);
 text(s,"Illustrative record layout",68,548,900,36,24,true);
 text(s,'seq = "ACGT…[remaining DNA]…"     label = 1 (enhancer)',68,591,1130,42,25);
 break;
 case 7:
 s=slide(p,"Human Regulatory separates three element types",gb+src+"Original GenomicBenchmarks v0 archive. Actual test counts from data labels 0 enhancer, 1 OCR, 2 promoter. Lengths 71-802 bp in the benchmark assets, median across total dataset 401 bp. All 289061 sequences verified against GRCh38 during mapping.");
 table(s,[["Label","Class","Test examples"],["0","Enhancer","21,378"],["1","Open chromatin region","17,476"],["2","Promoter","18,859"]],[180,650,314],164,275,29);
 body(s,"289,061 sequences in total\n71–802 bases per sequence\nPublished labels come from the Ensembl Regulatory Build",478,148,28);
 foot(s,"The model pads DNA and annotation inputs to 1,024 positions.");
 break;
 case 8:
 s=slide(p,"CADD inputs used in each comparison",src+"ClinVar actual HPC PCA summary has 74 numeric fields and 38 PCs. Saved k-means metadata and VQ checkpoints confirm PC1-PC38. SCREEN saved checkpoints confirm 15 columns. Cohn corrected configuration 15, Human Regulatory corrected 19. Completed Ensembl model DNA only; planned 5 PhyloP inputs never completed. Current shared policy excludes GC/CpG and mutation/population neighborhood summaries.");
 table(s,[["Dataset","Latest feature set","Version and status"],["ClinVar","74 fields, reduced to 38 PCs","Existing broad annotation workflow"],["SCREEN","15 conservation fields","Existing run; fitting split needs correction"],["Cohn","15 conservation fields","Corrected from 25; test completed"],["Human Regulatory","15 conservation + 4 miRNA fields","Corrected from 31; VQ-VAE test queued"],["Ensembl enhancers","DNA only","Token comparison incomplete"]],[270,444,430],150,430,24);
 foot(s,"Excluded families include GC, CpG, Dist2Mutation, Freq*, Rare* and Sngl*. Direct label sources depend on the task.");
 break;
 case 9:
 s=slide(p,"Exact columns for the corrected regulatory tasks",src+"Gene-Annotation/config.py SCREEN_NUMERICAL_COLS, COHN_NUMERICAL_COLS, REGULATORY_NUMERICAL_COLS. These fields meet the agreed exclusion list; complete absence of indirect proxies has not been established. CADD definitions https://cadd.gs.washington.edu/static/ReleaseNotes_CADD_v1.7.pdf");
 table(s,[["Feature family","Columns"],["Conservation probabilities","priPhCons, mamPhCons, verPhCons"],["Conservation / acceleration","priPhyloP, mamPhyloP, verPhyloP"],["Background selection","bStatistic"],["GERP","GerpRS, GerpRSpval, GerpN, GerpS"],["Zoonomia","ZooPriPhyloP, ZooVerPhyloP, ZooRoCC, ZooUCE"],["Human Regulatory extras","targetScan, mirSVR-Score, mirSVR-E, mirSVR-Aln"]],[330,814],148,440,25);
 foot(s,"SCREEN and corrected Cohn use the first 15 columns. Corrected Human Regulatory adds the four miRNA columns.");
 break;
 case 10:
 s=slide(p,"Fitting and evaluation controls",src+"Cohn data/manifest.json and mapping.json. Regulatory corrected projection preserves verified fit-eligible loci and split identities. Existing baseline is retained. Selection uses validation and evaluates selected model once per method. SCREEN audit reconstructs seed42 training chunks including 18 heldout chromosome8/9 files; not immutable historical hashes. ClinVar fitting not aligned with downstream blocks.");
 table(s,[["Stage","Cohn and Human Regulatory","SCREEN and ClinVar"],["Scaler and codebooks","Fit on eligible training loci","Legacy chunks need downstream-aligned refitting"],["Shared genomic positions","Held-out overlap excluded from fitting","Historical fitting provenance incomplete"],["Hyena selection","Fixed internal validation split","Separate validation split"],["Final evaluation","Published held-out test split","Stored held-out test split"]],[265,465,414],156,365,24);
 foot(s,"Cohn codebooks used 9.35 million eligible loci. Human Regulatory used up to 1 million sampled loci per reference base.");
 break;
 case 11:
 s=slide(p,"Latest test accuracy across the three methods",src+"ClinVar neural_head test accuracy from evaluation_metrics.json. SCREEN historical screen_results.json. Cohn corrected kmeans3e-4 .7856937248128958 and vqvae6e-4 .7774899251583189. DNA Cohn .7189119170984456 selected by validation at6e-4. HumanReg corrected kmeans .9171763727409769. DNA .9337584253114549. VQ test job4279218 pending priority at last check2026-11-22. Ensembl DNA .8277042298999031.");
 table(s,[["Task","DNA only","DNA + k-means","DNA + VQ-VAE"],["ClinVar, neural head","90.04%","94.38%","93.67%"],["SCREEN, historical","37.81%","42.54%","44.76%"],["Cohn, corrected","71.89%","78.57%","77.75%"],["Ensembl enhancers","82.77%","Incomplete","Incomplete"],["Human Regulatory, corrected","93.38%","91.72%","Test queued"]],[400,230,257,257],150,395,25);
 foot(s,"One seed per setting. SCREEN and ClinVar retain fitting-provenance limitations. Pending scores have no numeric value.");
 break;
 case 12:
 s=slide(p,"Effect of removing neighborhood summaries",src+"Historical Cohn annotation rate selected on validation: kmeans3e-4 .7823834196891192, vqvae6e-4 .783678756476684. Corrected Cohn values .7856937248128958 and .7774899251583189. Historical HumanReg km .9161367456205708, vq .9242111829223918. Corrected HumanReg km .9171763727409769. Changes calculated using unrounded values, pp.");
 table(s,[["Comparison","Earlier set","Corrected set","Change"],["Cohn + k-means","78.24% (25 fields)","78.57% (15 fields)","+0.33 pp"],["Cohn + VQ-VAE","78.37% (25 fields)","77.75% (15 fields)","−0.62 pp"],["Human Regulatory + k-means","91.61% (31 fields)","91.72% (19 fields)","+0.10 pp"],["Human Regulatory + VQ-VAE","92.42% (31 fields)","Test queued","Pending"]],[380,280,280,204],155,350,24);
 body(s,"Cohn retains an improvement with the corrected columns.\nHuman Regulatory k-means remains below its DNA baseline.",545,80,27);
 break;
 case 13:
 s=slide(p,"Corrected Cohn results",src+"All scores on the same6948 officialtest rows. Differences from DNA baseline computed unrounded: km6.67818077144502pp vq5.85780080598733pp. Paper DNA target74.2% is a DNA-only external comparator, CADD runs have auxiliary features. "+paper);
 chart(s,["DNA only","DNA + k-means","DNA + VQ-VAE"],[{name:"Test accuracy (%)",values:[71.89119170984456,78.56937248128958,77.7489925158319],fill:C.dna,points:[{idx:0,fill:C.dna},{idx:1,fill:C.km},{idx:2,fill:C.vq}]}],105,155,1070,405);
 foot(s,"6,948 test examples. Gains over our DNA baseline are +6.68 pp for k-means and +5.86 pp for VQ-VAE.");
 break;
 case 14:
 s=slide(p,"ClinVar accuracy and ranking performance",src+"rf_tokenized_checkpoints/{base_only_glrb_4255049,kmeans_glrb_4043548,vqvae_glrb_4043550}/evaluation_metrics.json. Neural_head and random_forest separate classifiers. AUPRC average precision. Metadata confirms noGC/CpGPosRawScorePHRED inactual PCA. Unaligned legacy fit limitsclaims.");
 table(s,[["Classifier / metric","DNA only","k-means","VQ-VAE"],["Neural accuracy","90.04%","94.38%","93.67%"],["Neural AUROC","79.45%","95.12%","94.04%"],["Neural AUPRC","50.45%","82.99%","79.51%"],["Random-forest accuracy","89.17%","94.28%","93.52%"],["Random-forest AUPRC","50.57%","82.59%","78.66%"]],[400,230,257,257],150,385,25);
 foot(s,"143,761 test variants. Legacy PCA/codebook fitting needs alignment with held-out genomic blocks.");
 break;
 case 15:
 s=slide(p,"SCREEN accuracy and class balance",src+"screen_results.json and split_manifest.json fromSCREEN. MacroF1 fractions .268084368549641 .3032004905322919 .30559316238226886; macroAUPRC .28301570400773673 .31942518478779836 .3207130561272975. MajoritydELS64486/97951=65.83%. Weighted training objective; observed accuracy alone lowerthan majorityclass baseline.");
 table(s,[["Test metric","DNA only","k-means","VQ-VAE"],["Accuracy","37.81%","42.54%","44.76%"],["Macro F1","26.81%","30.32%","30.56%"],["Macro AUPRC","28.30%","31.94%","32.07%"]],[400,230,257,257],165,290,28);
 body(s,"The largest class contains 65.83% of the test examples.\nMacro metrics give each class equal weight.",505,104,28);
 foot(s,"Codebook fitting used legacy chunk splits that may expose held-out chromosome positions.");
 break;
 case 16:
 s=slide(p,"Historical curves show overfitting",src+"Cohn3e-4 DNA historical bestvalepoch2, valaccuracy .7299760191846523; final .6887290167865707. Ensembl1e-4bestepoch5 .8173084685557439 final .788326471300557. Native charts plot train/validationcrossentropy from storedhistories. Correctedruns curvenotavailablelocalatdeckcreation; thesechartshistoricalonly.");
 const losses=input.curves;
 text(s,"Cohn DNA, 3e-4",68,142,550,40,25,true);
 chart(s,losses.cohn.map(v=>String(v.epoch)),[{name:"Training loss",values:losses.cohn.map(v=>v.train_loss),line:{fill:C.dna,width:2},marker:{symbol:"none"}},{name:"Validation loss",values:losses.cohn.map(v=>v.validation.loss),line:{fill:C.vq,width:2},marker:{symbol:"none"}}],68,190,550,365,"line",5,0);
 text(s,"Ensembl DNA, 1e-4",670,142,550,40,25,true);
 chart(s,losses.ensembl.map(v=>String(v.epoch)),[{name:"Training loss",values:losses.ensembl.map(v=>v.train_loss),line:{fill:C.dna,width:2},marker:{symbol:"none"}},{name:"Validation loss",values:losses.ensembl.map(v=>v.validation.loss),line:{fill:C.vq,width:2},marker:{symbol:"none"}}],670,190,550,365,"line",3.5,0);
 foot(s,"Epochs run left to right. Training loss falls while validation loss rises. Final reported scores use selected checkpoints.");
 break;
 case 17:
 s=slide(p,"Current findings and remaining experiments",src+"Status2026-11-22 testjob4279218 pending priority. CorrectedCohn showsgains bothmethods onone seed. HumanRegkmeansbelowDNA. Three seedsproposed notcompleted, continuousfusion/CADDonlycontrolsnotcompleted. SCREENClinVarsplitrefitsnotyet submitted.");
 body(s,"Corrected Cohn improves over the DNA baseline with both tokenizers.\n\nHuman Regulatory k-means remains below DNA alone.\nThe final VQ-VAE test is queued.\n\nNext comparisons need matched seeds, CADD-only controls\nand continuous-feature fusion.\n\nSCREEN and ClinVar require corrected preprocessing splits.",155,445,29);
 break;
 case 18:case 19:
 s=slide(p,k===18?"ClinVar CADD columns, part 1":"ClinVar CADD columns, part 2",src+"Exact74numericinputsfromactual HPC /cta/users/rad.jar83/datasets/cadd_pca/pca_summary.json; reducedto38PCsbothkmeansVQ. Metadata categoricalcolumnsnotPCinputs. Names verified2026-11-20.");
 const names=input.clinvar.slice(k===18?0:37,k===18?37:74);
 text(s,names.slice(0,13).join("\n"),68,155,350,450,23);
 text(s,names.slice(13,26).join("\n"),460,155,350,450,23);
 text(s,names.slice(26).join("\n"),850,155,350,450,23);
 foot(s,"74 numeric source fields feed 38 PCA components. Both tokenizers consume the same PC1–PC38 inputs.");
 break;
 }
 }
 return {previousCount:n,slideCount:p.slides.items.length};
}
