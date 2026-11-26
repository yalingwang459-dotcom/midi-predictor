# v300 native order; v301 causal features; v302 matched adaptation: rejected

2026-11-26 Asia/Shanghai. No Studio/backend/installer rollout or musicality certification.

## Native order baseline

Original pretrained checkpoint, unchanged native support(onepiano,maxpoly1,all128pitches) and fixed v28238inputs ×2streams ×24notes. Comparevtip(original velocity/time/instrument/pitch) withipvt(fixedinstrument/pitch/velocity/time). All152trajectoriescomplete;3,648pairs. All1,824vtipnativepairs exactly reproducev282. For all1,824ipvtpitchqueries, runtime observer verifies ctx==h_proj(observedh)+fixedpianoembedding, maxdifference0. No futuretargettime/velocity embeddings at the pitch query. No added exit cap, reroll, pitch forcing, penalty or duration repair. The order changes native factorization and random draw assignment;not a weights-only or equal-musical-draw causal comparison.

Paired76trajectories:Same8vtip1→ipvt2(1removed,2introduced);AB8vtip2→ipvt3(2removed,3introduced). Direction12/constantstep8zero. Thus changingorderalone fails. Independent verifier checksalltracearithmetic/originalbaseline/flags and reexecutes96ipvtpairs across4fixedtrajectories;itdoesnotindependentlyrepeatall1,824contextobserverassertions.

## Causal source features

v301features=tanh(h_proj(lastobservedstate)+fixedpianoembedding1), with no targettime,velocity or pitch in recurrentcontext/query features. Goldpitch appears only as supervisedlabel. Cacheall5,068instrumentalrows plus oldvocal1,240developmentrows (notvocalTRAIN). 12native-prefix comparisons perdomaincheckbatchedfeaturestates. Existingv297causalboundary/sourceprovenanceverification retained. Originalpretrainedweights unchanged during extraction. Caches outsideGit with hashes.

Gold-conditionedv298features retained as explicit comparison, not mislabeled causal. Newsourcecausalmetrics represent pitch distribution conditioned only on observedcompletednotes/fixedinstrument, not full duration/velocity prediction or aesthetics. Prior goldconditioning was valid teacher forcing for vtip, not a demonstrated software bug or futurepitchinputleak. This study tests alignment, not assumes it causes loops.

## Matched training

Torinesi4,541TRAINpositions only,Riedingwholework excluded. Arms gold-conditioned andcausal, seeds17/29,200updates ×48draws,shuffledcompletepermutations,botharmsidenticalrowdraws/labels. AllTRAINtargetsseen2or3times,2completeepochs+518queries. Sameoriginalparent,pitchprojectiononly,frozenbackbone/embeddings/sharedprojection/rhythmheads;AdamWlr1e-4/defaultweightdecay,clip1,evalmode,CEonly,nooversampling,auxiliarygate or decoderrepair. Goldcontrols exactly reproducev299instrumentalpermutationheads/losses/draws andvtipnativeevents.

800actualoptimizeroperations:400knowncontrolreplication+400newcausalfeaturetrainingupdates. Separateverification replaysall800;not counted again as newcandidates. Fourcheckpoints, not800independenttrials. EvaluateEACHhead underBOTHnativeorders on8fixedcases(4old+4Riedingprefixstreams),24noteseach,1,536trainedpairs total. Parentbothorders evaluated too. Both featureconditionings source-scored for eachhead;primarysourcecomparison uses causalfeatures for allheads/parent,avoiding comparisons across incompatible gold/causalmetrics.

Repeateddevelopment andunknownLakh/alias/editionexposure remain;originalsourceensemble/segment/performance-timing limitations persist. Neither newgold nor causalcontext gives independent final-test or commercial clearance.

## Results and rejection

Oncausal oldvocaldevelopment,parentexactexits8/62,genuinerepeats46/63,background355/1115. Goldheads exits6/4,repeats43/42,background358/350;causalheads exits6/4,repeats43/44,background361/353. Causalheadretention/exitacceptance failsbothseeds.

OncausalRiedinggeneralpitch,parent182/526,gold189/189,causal188/187. Bothcausalheadstop1increaseparentbutneitherimprovesgoldcontrol,andmeanNLLworsensversusparent(2.099→2.144/2.155). TheoneRieding3sameexitremainswrong0/1all;nogenuine3samecontinuationthere. Do not call this a musicalitywin.

On8rawfixtures,allheadscompleteall24notes. ParentvtipSame8=1,ipvt=1. Bothgoldandcausalheads:vtip2,ipvt1,AB8zero. IPVTstillloopsold10/stream17;VTIPhasold10/streams17and29. No complete76fixturetestfortrainedheads or newhumanlisteningpassafterthesefailures. Rejectbothcausalheads;nofavorable-seedselectionorStudiochange.

## Verification and remaining task gap

All800updatesreplayedbitexact,checkpoint/optimizerbuffersandpermutation/RNGresumestatechecked,allsourcecohortmetricsrecomputed,matchedcoverage/rowsverified. Goldcontrols matchv299exactly. All1,536trainedpairs/flags structurallychecked,selected192causalnativepairsexactlyregenerated. Fulloriginalparentvtip8fixturesmatchpreviousstudy. Largehead/optimizer/featurebinariesexternalcache,NOTGit-backed;hashesandprotocols/source/native tracesarchived.

Allcurrentadaptationrowsrequireatleast3observednotes andmax16;theuser's1-note/2-noteinitialautocompletecontextsareNOTcoveredbythesourceadaptationprotocol. Pretrainedmodelmayhaveotherexposure,butthisfinetuningcoveragegapmustnotbeignored. Itisahypothesis,notprovenloopcause. Nexttestsourcecontextlengthcoveragewithfixed1/2/4/8/16observedlengthsfromgenuinesourcehistories,withoutinventingnotes or leakingtargets,and matchednativechecks. Do not simplyextendthisunchangedfailedheadobjective orannouncealignmentassolvedmusicity.
