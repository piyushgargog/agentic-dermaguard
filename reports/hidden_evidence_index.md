# Evidence pack - hidden run

- Run mode: level2-system
- Created (UTC): 2026-10-31T04:45:51Z
- Commit: not recorded in the manifest
- Images: 200

## Checkpoints and configs (from the manifest)
- Checkpoint runs/effb0_s42: aecf26e79f36feb8d4d62550d628a3001fb50c1683fb352ccf9d89905c3fcc44
- Checkpoint runs/convnext_t_s42: f74559f30a150c3e76b5fcfb18afcbae53f955279f8c9367ceb03f16c30d5fb9
- Checkpoint runs/effb3_s42: 9bc2d0fc3608fd3eb8773ca3bd481d767a1bda67ca707dfc0e0591b7b9f356c9
- Config class_bias.json: 11770d782b5fe5551ac2127d2c8e84925a61f86fcabd561d6386d65ff721e01b
- Config conformal.json: c9926a679c4dbec06a5f1a44c489a4e1862f99b8d637606a2f30bb214756bcdf
- Config context_prior.json: 556aa3d3aab9fbcb747b8e09148f216300894b4d02cfd31c857e48c4db87ec35
- Config evidence.json: a5517169e19e8f10617ad799f7950e629a2787979ba6d16fd11b2a713ffc8f10
- Config lesion_model.json: eab305c93a59f7dec6396c68a4caad2eac5abf37a3c7983403e85597955a9e44
- Config quality_thresholds.json: 39eae9573d0d6efa9fc65a6861d8f8587cbad2aacc314595076f6981b4f4b130
- Config safety_policy.json: 93017853dea8aba101389337aba488e481cf6e579273981e5ef49119115f3c11
- Config triage_policy.json: d386e4ae1db10da6cc496b763cf882229066cca3588c02590b16c2d314819e52
- Submission file: health_submission.csv
- Submission sha256: 4cb5c15a752627018f3b2b1641ed6f9bab800e1d095601545148ad2fb4bc7408
- Audit entries: 200
- Audit head: 3d78d44d9bc57175f1d8a9c44e79213f60ea54de12e2e1b32f1d1b886b84caff
- Merkle root: b722f61fe52d368b772ed6ef9c58dcbd46bcc7f1c97db725bfa65c83042ca561
- System sha256: aac5a86986331f08c20cbd0335a034e2f44a67fa7a1ce2832b4f1c050cff2678

## Decisions
- AUTO_TRIAGE: 118
- REFER: 65
- RE_IMAGE: 17

## A5 triggers (cases per trigger)
- conformal_high_risk_not_excluded: 15
- context_risk_vs_benign: 5
- degraded_image_borderline: 15
- lesion_suspicion_vs_benign: 3
- model_disagreement: 44
- unreliable_lesion_evidence: 69
- unstable_prediction: 13

## A3 and A4 coverage
- A3 lesion scored: 131 of 200
- A3 unreliable / not scored: 69
- A4 age present: 198 of 200
- A4 sex present: 198 of 200
- A4 site present: 194 of 200

## Cases
| Image | Prediction | Decision | A1 | A5 | Case file |
| --- | --- | --- | --- | --- | --- |
| ISIC_0024396 | df | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0024396.md) |
| ISIC_0024535 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0024535.md) |
| ISIC_0024536 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0024536.md) |
| ISIC_0024554 | bkl | REFER | PASS | VETO | [case](cases/ISIC_0024554.md) |
| ISIC_0024583 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0024583.md) |
| ISIC_0024586 | nv | AUTO_TRIAGE | WARN | OK | [case](cases/ISIC_0024586.md) |
| ISIC_0024640 | mel | RE_IMAGE | FAIL | OK | [case](cases/ISIC_0024640.md) |
| ISIC_0024786 | bkl | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0024786.md) |
| ISIC_0024807 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0024807.md) |
| ISIC_0024826 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0024826.md) |
| ISIC_0024840 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0024840.md) |
| ISIC_0024904 | bcc | REFER | PASS | OK | [case](cases/ISIC_0024904.md) |
| ISIC_0024926 | nv | REFER | PASS | VETO | [case](cases/ISIC_0024926.md) |
| ISIC_0024972 | mel | REFER | WARN | VETO | [case](cases/ISIC_0024972.md) |
| ISIC_0025008 | mel | REFER | PASS | VETO | [case](cases/ISIC_0025008.md) |
| ISIC_0025012 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025012.md) |
| ISIC_0025055 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025055.md) |
| ISIC_0025056 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025056.md) |
| ISIC_0025073 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0025073.md) |
| ISIC_0025083 | bkl | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0025083.md) |
| ISIC_0025114 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025114.md) |
| ISIC_0025186 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025186.md) |
| ISIC_0025234 | mel | REFER | WARN | CAUTION | [case](cases/ISIC_0025234.md) |
| ISIC_0025236 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0025236.md) |
| ISIC_0025270 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025270.md) |
| ISIC_0025376 | nv | REFER | PASS | VETO | [case](cases/ISIC_0025376.md) |
| ISIC_0025388 | bkl | AUTO_TRIAGE | WARN | CAUTION | [case](cases/ISIC_0025388.md) |
| ISIC_0025394 | nv | RE_IMAGE | FAIL | VETO | [case](cases/ISIC_0025394.md) |
| ISIC_0025403 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025403.md) |
| ISIC_0025459 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025459.md) |
| ISIC_0025565 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025565.md) |
| ISIC_0025577 | akiec | REFER | PASS | CAUTION | [case](cases/ISIC_0025577.md) |
| ISIC_0025646 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025646.md) |
| ISIC_0025684 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0025684.md) |
| ISIC_0025706 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025706.md) |
| ISIC_0025732 | mel | REFER | PASS | OK | [case](cases/ISIC_0025732.md) |
| ISIC_0025802 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025802.md) |
| ISIC_0025807 | vasc | REFER | WARN | VETO | [case](cases/ISIC_0025807.md) |
| ISIC_0025826 | bcc | RE_IMAGE | FAIL | OK | [case](cases/ISIC_0025826.md) |
| ISIC_0025833 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0025833.md) |
| ISIC_0025870 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0025870.md) |
| ISIC_0026007 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026007.md) |
| ISIC_0026033 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026033.md) |
| ISIC_0026041 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026041.md) |
| ISIC_0026069 | nv | REFER | PASS | VETO | [case](cases/ISIC_0026069.md) |
| ISIC_0026130 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026130.md) |
| ISIC_0026375 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026375.md) |
| ISIC_0026404 | mel | REFER | PASS | VETO | [case](cases/ISIC_0026404.md) |
| ISIC_0026435 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026435.md) |
| ISIC_0026472 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026472.md) |
| ISIC_0026503 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026503.md) |
| ISIC_0026504 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026504.md) |
| ISIC_0026646 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026646.md) |
| ISIC_0026690 | bkl | REFER | PASS | VETO | [case](cases/ISIC_0026690.md) |
| ISIC_0026744 | bkl | REFER | PASS | VETO | [case](cases/ISIC_0026744.md) |
| ISIC_0026849 | bcc | REFER | PASS | VETO | [case](cases/ISIC_0026849.md) |
| ISIC_0026877 | mel | REFER | WARN | VETO | [case](cases/ISIC_0026877.md) |
| ISIC_0026880 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026880.md) |
| ISIC_0026916 | mel | REFER | PASS | OK | [case](cases/ISIC_0026916.md) |
| ISIC_0026936 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026936.md) |
| ISIC_0026986 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0026986.md) |
| ISIC_0026998 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0026998.md) |
| ISIC_0027002 | nv | RE_IMAGE | FAIL | CAUTION | [case](cases/ISIC_0027002.md) |
| ISIC_0027010 | mel | REFER | PASS | CAUTION | [case](cases/ISIC_0027010.md) |
| ISIC_0027247 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0027247.md) |
| ISIC_0027258 | mel | REFER | WARN | VETO | [case](cases/ISIC_0027258.md) |
| ISIC_0027301 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0027301.md) |
| ISIC_0027331 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0027331.md) |
| ISIC_0027374 | bkl | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0027374.md) |
| ISIC_0027436 | akiec | REFER | WARN | VETO | [case](cases/ISIC_0027436.md) |
| ISIC_0027472 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0027472.md) |
| ISIC_0027477 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0027477.md) |
| ISIC_0027578 | mel | REFER | PASS | OK | [case](cases/ISIC_0027578.md) |
| ISIC_0027592 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0027592.md) |
| ISIC_0027614 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0027614.md) |
| ISIC_0027636 | nv | REFER | PASS | VETO | [case](cases/ISIC_0027636.md) |
| ISIC_0027764 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0027764.md) |
| ISIC_0027914 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0027914.md) |
| ISIC_0027959 | nv | REFER | PASS | VETO | [case](cases/ISIC_0027959.md) |
| ISIC_0028028 | nv | AUTO_TRIAGE | WARN | CAUTION | [case](cases/ISIC_0028028.md) |
| ISIC_0028035 | bcc | REFER | PASS | CAUTION | [case](cases/ISIC_0028035.md) |
| ISIC_0028078 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0028078.md) |
| ISIC_0028113 | bcc | REFER | PASS | CAUTION | [case](cases/ISIC_0028113.md) |
| ISIC_0028169 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0028169.md) |
| ISIC_0028176 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0028176.md) |
| ISIC_0028205 | nv | REFER | PASS | VETO | [case](cases/ISIC_0028205.md) |
| ISIC_0028207 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0028207.md) |
| ISIC_0028380 | nv | AUTO_TRIAGE | WARN | OK | [case](cases/ISIC_0028380.md) |
| ISIC_0028393 | akiec | REFER | PASS | VETO | [case](cases/ISIC_0028393.md) |
| ISIC_0028478 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0028478.md) |
| ISIC_0028512 | mel | REFER | PASS | VETO | [case](cases/ISIC_0028512.md) |
| ISIC_0028555 | bkl | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0028555.md) |
| ISIC_0028560 | mel | REFER | PASS | VETO | [case](cases/ISIC_0028560.md) |
| ISIC_0028629 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0028629.md) |
| ISIC_0028668 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0028668.md) |
| ISIC_0028835 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0028835.md) |
| ISIC_0028840 | bkl | REFER | PASS | VETO | [case](cases/ISIC_0028840.md) |
| ISIC_0028888 | nv | AUTO_TRIAGE | WARN | CAUTION | [case](cases/ISIC_0028888.md) |
| ISIC_0028980 | bcc | REFER | WARN | CAUTION | [case](cases/ISIC_0028980.md) |
| ISIC_0029044 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0029044.md) |
| ISIC_0029160 | nv | REFER | PASS | VETO | [case](cases/ISIC_0029160.md) |
| ISIC_0029225 | nv | AUTO_TRIAGE | WARN | CAUTION | [case](cases/ISIC_0029225.md) |
| ISIC_0029240 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0029240.md) |
| ISIC_0029269 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0029269.md) |
| ISIC_0029274 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0029274.md) |
| ISIC_0029289 | nv | REFER | WARN | VETO | [case](cases/ISIC_0029289.md) |
| ISIC_0029291 | bkl | REFER | WARN | VETO | [case](cases/ISIC_0029291.md) |
| ISIC_0029308 | bkl | RE_IMAGE | FAIL | CAUTION | [case](cases/ISIC_0029308.md) |
| ISIC_0029334 | nv | RE_IMAGE | FAIL | CAUTION | [case](cases/ISIC_0029334.md) |
| ISIC_0029394 | bkl | REFER | PASS | VETO | [case](cases/ISIC_0029394.md) |
| ISIC_0029405 | bcc | REFER | PASS | VETO | [case](cases/ISIC_0029405.md) |
| ISIC_0029453 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0029453.md) |
| ISIC_0029500 | akiec | REFER | PASS | CAUTION | [case](cases/ISIC_0029500.md) |
| ISIC_0029514 | vasc | REFER | PASS | VETO | [case](cases/ISIC_0029514.md) |
| ISIC_0029589 | nv | REFER | PASS | VETO | [case](cases/ISIC_0029589.md) |
| ISIC_0029598 | bcc | REFER | PASS | VETO | [case](cases/ISIC_0029598.md) |
| ISIC_0029615 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0029615.md) |
| ISIC_0029658 | nv | AUTO_TRIAGE | WARN | CAUTION | [case](cases/ISIC_0029658.md) |
| ISIC_0029806 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0029806.md) |
| ISIC_0029822 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0029822.md) |
| ISIC_0029860 | akiec | REFER | PASS | VETO | [case](cases/ISIC_0029860.md) |
| ISIC_0029874 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0029874.md) |
| ISIC_0029878 | bkl | AUTO_TRIAGE | WARN | OK | [case](cases/ISIC_0029878.md) |
| ISIC_0029910 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0029910.md) |
| ISIC_0030010 | bcc | REFER | PASS | CAUTION | [case](cases/ISIC_0030010.md) |
| ISIC_0030096 | bcc | REFER | WARN | CAUTION | [case](cases/ISIC_0030096.md) |
| ISIC_0030140 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0030140.md) |
| ISIC_0030157 | nv | AUTO_TRIAGE | WARN | OK | [case](cases/ISIC_0030157.md) |
| ISIC_0030158 | akiec | REFER | PASS | VETO | [case](cases/ISIC_0030158.md) |
| ISIC_0030180 | mel | RE_IMAGE | FAIL | VETO | [case](cases/ISIC_0030180.md) |
| ISIC_0030199 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0030199.md) |
| ISIC_0030381 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0030381.md) |
| ISIC_0030478 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0030478.md) |
| ISIC_0030482 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0030482.md) |
| ISIC_0030520 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0030520.md) |
| ISIC_0030602 | akiec | REFER | PASS | VETO | [case](cases/ISIC_0030602.md) |
| ISIC_0030631 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0030631.md) |
| ISIC_0030677 | akiec | REFER | PASS | VETO | [case](cases/ISIC_0030677.md) |
| ISIC_0030740 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0030740.md) |
| ISIC_0030776 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0030776.md) |
| ISIC_0030833 | bkl | REFER | PASS | VETO | [case](cases/ISIC_0030833.md) |
| ISIC_0030899 | nv | REFER | WARN | VETO | [case](cases/ISIC_0030899.md) |
| ISIC_0030964 | akiec | REFER | PASS | VETO | [case](cases/ISIC_0030964.md) |
| ISIC_0030989 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0030989.md) |
| ISIC_0031061 | bkl | REFER | PASS | VETO | [case](cases/ISIC_0031061.md) |
| ISIC_0031077 | nv | REFER | PASS | VETO | [case](cases/ISIC_0031077.md) |
| ISIC_0031117 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0031117.md) |
| ISIC_0031327 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0031327.md) |
| ISIC_0031385 | nv | REFER | PASS | VETO | [case](cases/ISIC_0031385.md) |
| ISIC_0031445 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0031445.md) |
| ISIC_0031447 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0031447.md) |
| ISIC_0031495 | bkl | RE_IMAGE | FAIL | CAUTION | [case](cases/ISIC_0031495.md) |
| ISIC_0031516 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0031516.md) |
| ISIC_0031555 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0031555.md) |
| ISIC_0031587 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0031587.md) |
| ISIC_0031722 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0031722.md) |
| ISIC_0031753 | bkl | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0031753.md) |
| ISIC_0031865 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0031865.md) |
| ISIC_0032029 | nv | REFER | PASS | VETO | [case](cases/ISIC_0032029.md) |
| ISIC_0032054 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0032054.md) |
| ISIC_0032161 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0032161.md) |
| ISIC_0032189 | df | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0032189.md) |
| ISIC_0032194 | bcc | REFER | PASS | OK | [case](cases/ISIC_0032194.md) |
| ISIC_0032197 | nv | REFER | WARN | VETO | [case](cases/ISIC_0032197.md) |
| ISIC_0032248 | mel | REFER | PASS | OK | [case](cases/ISIC_0032248.md) |
| ISIC_0032414 | bcc | REFER | PASS | VETO | [case](cases/ISIC_0032414.md) |
| ISIC_0032448 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0032448.md) |
| ISIC_0032578 | nv | AUTO_TRIAGE | WARN | OK | [case](cases/ISIC_0032578.md) |
| ISIC_0032582 | nv | RE_IMAGE | FAIL | OK | [case](cases/ISIC_0032582.md) |
| ISIC_0032640 | nv | REFER | PASS | VETO | [case](cases/ISIC_0032640.md) |
| ISIC_0032678 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0032678.md) |
| ISIC_0032771 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0032771.md) |
| ISIC_0032793 | nv | RE_IMAGE | FAIL | CAUTION | [case](cases/ISIC_0032793.md) |
| ISIC_0032886 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0032886.md) |
| ISIC_0032940 | mel | RE_IMAGE | FAIL | CAUTION | [case](cases/ISIC_0032940.md) |
| ISIC_0032956 | nv | RE_IMAGE | FAIL | CAUTION | [case](cases/ISIC_0032956.md) |
| ISIC_0033040 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0033040.md) |
| ISIC_0033121 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0033121.md) |
| ISIC_0033163 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0033163.md) |
| ISIC_0033187 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0033187.md) |
| ISIC_0033232 | nv | RE_IMAGE | FAIL | OK | [case](cases/ISIC_0033232.md) |
| ISIC_0033264 | bkl | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0033264.md) |
| ISIC_0033371 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0033371.md) |
| ISIC_0033433 | nv | REFER | PASS | VETO | [case](cases/ISIC_0033433.md) |
| ISIC_0033441 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0033441.md) |
| ISIC_0033496 | mel | REFER | PASS | OK | [case](cases/ISIC_0033496.md) |
| ISIC_0033502 | nv | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0033502.md) |
| ISIC_0033612 | nv | RE_IMAGE | FAIL | VETO | [case](cases/ISIC_0033612.md) |
| ISIC_0033632 | nv | REFER | WARN | CAUTION | [case](cases/ISIC_0033632.md) |
| ISIC_0033732 | bkl | AUTO_TRIAGE | WARN | OK | [case](cases/ISIC_0033732.md) |
| ISIC_0033767 | nv | RE_IMAGE | FAIL | CAUTION | [case](cases/ISIC_0033767.md) |
| ISIC_0033850 | mel | RE_IMAGE | FAIL | VETO | [case](cases/ISIC_0033850.md) |
| ISIC_0033881 | bkl | AUTO_TRIAGE | PASS | CAUTION | [case](cases/ISIC_0033881.md) |
| ISIC_0033901 | mel | REFER | WARN | CAUTION | [case](cases/ISIC_0033901.md) |
| ISIC_0034129 | nv | AUTO_TRIAGE | PASS | OK | [case](cases/ISIC_0034129.md) |
| ISIC_0034169 | mel | REFER | WARN | VETO | [case](cases/ISIC_0034169.md) |
| ISIC_0034264 | nv | AUTO_TRIAGE | WARN | CAUTION | [case](cases/ISIC_0034264.md) |
| ISIC_0034270 | nv | REFER | PASS | VETO | [case](cases/ISIC_0034270.md) |
| ISIC_0034299 | bcc | RE_IMAGE | FAIL | CAUTION | [case](cases/ISIC_0034299.md) |
| ISIC_0034310 | nv | REFER | PASS | VETO | [case](cases/ISIC_0034310.md) |
