# v299 complete source coverage versus replacement: rejected

2026-11-26 Asia/Shanghai. Fixed study, no Studio/backend/installer changes, automatic promotion or aesthetic quality claim.

## Design

2samplers(replacement/completepermutation)×2corpora(vocal/Torinesi)×2seeds17/29×200updates=1,600actual optimizer operations. Everyrun batch48 gives9,600draws;lr1e-4AdamW/defaultweightdecay,clip1,evalmode,originalparent,onlypitchprojection. Same cached gold-time/velocity conditional source features; frozen recurrentcontext/rhythm parameters. No repeat-class replay, auxiliary loss, inference cap/gate/reroll or decoderchange. This is NOT complete convergence or all-layer training.

VocalTRAIN4,774targets,Torinesi4,541. Replacement chooses independent draws with replacement. Completepermutation shuffles entiretrainpool with seededPythonRNG, exhausts allpositions before reshuffling, and carries tails across minibatch/epoch boundaries without dropping/reweighting.9,600draws ensure2completeepochs plus52vocal/518instrumental extraqueries from third shuffled epoch. Equalupdate/query budget, not equalepochs or unique-example exposure. Fixedfinal200/no seedselection. Allprotocol/case identities frozen before outputs.

The first64updates in each replacementrun reproducev298exactly (256known-prefix operations);544replacementsteps beyond that prefix plus800permutationsteps are1,344additionalexperimentaloperations. These8runs are controlled finite comparisons, not1,600new independent candidates. Separateverification replays all1,600steps;not counted again as training.

Personalresearch TRAINadmission/group exclusions fromv297preserved. Rieding entirework staysoutsideTRAIN. Oldvocaldevelopment1,240rows plusRieding527 evaluate allconditions; repeateddevelopment,ensembleparts/segmentation and unknownLakh exposure limits remain. Conditional source metric includesgold future timing/velocity, not rawcomplete-next-note accuracy. No new rights or final-test clearance.

## Actual coverage

Permutationvocalbothseeds seeall4,774targets;instrumentalall4,541. Everytarget2or3times. Replacementvocalunique4,139/4,136;instrumental4,010/3,995. Replacementmincount amongseen1,max10/10(vocal),10/8(instrumental), while unseenpositions remain0. Sampler/optimizerfinalstate with RNG, order,cursor,completedepochs and checksums saved externally. Head/optimizer/featurebinariesNOTGit-backed or commerciallycleared.

## Results: reject all promotion

Parent oldvocaldevelopment:exactexits8/62,genuinerepeats46/63,background344/1115. Instrumentalreplacement:exits6/6,genuinerepeats42/45,background340/360;instrumentalpermutation:exits6/4,genuinerepeats40/45,background346/341. Both instrumental permutation seeds fail source retention/exit gates.

Rieding generalpitchparent192/526;instrumentalreplacement174/181;instrumentalpermutation188/199. One permutationseed increases top1versusparent but both have worseRiedingmeanNLL;not stable improvement. AllconditionsfailtheoneRieding3sameexit (0/1);nogenuine3samecontinuationinthatwork,soitsretentioncannotbeassessedthere.

Native8fixtures/checkpoint:parentSame8=1;instrumentalreplacement2/2andpermutation2/2,AB8zero. Samefailurepersistsdespitecompletecoverage. VocalreplacementSame8=2/1;vocalpermutation0/1,butvocalpermutationseed17hasgenuinerepeatretention40/63andbackground336/1115vsparent46/63and344/1115;seed29has51/63,360/1115butnoexactexitgain(8/62)andstillSame8. Do not cherry-pickzero-loopseed17orclaimnomusicalrepetitionproblem. Eightfixturesarelimited,notfull76benchmarkorhumanlisteningcertification.

## Verification and next decision

Reexecuteall1,600optimizerupdatesandcomparelosses/headweights/sourcecohortmetrics. Verifymandatorytwoepochcoverage,rowdrawsequence,finaloptimizerbuffersandPythonRNG/permutationorder/cursorstate;replacementfirst64matchesv298. Alltrainednativepairs/flagschecked;selectedinstrumentalnativepairsadditionallyregeneratedexactly;parentoriginal4trajectoriesmatchv282. Largecheckpointsremainexternalcachewithhashes.

This study removesmissedpositioncoverageasthesoleexplanationforthesespecificruns,NOTthepossibilitythatlargerbudget,dataquality,architectureorcontexttrainingmatter. Do not keep expanding this unchangedhead-onlyobjective merely becausefewcasesfit. Next requires revisitingtheconditionaltrainingtask/actualnativefactorizationandappropriatephrase-level instrumentalcoverage underfixedrawchecks, withgenuinerepeatretention preserved. No guaranteeof500msminimumMacperformance,trainedmusicity,orcommercialclearance.
