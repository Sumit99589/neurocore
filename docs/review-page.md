# Offline blinded rating form

Use this form for a separate human replication of the [blinded story rubric](blind-rubric.md). It provides no ratings or model identities. Keep any new human responses separate from the reported AI reviews.

## Prepare a packet

From the project root, run the following with Python 3.11 or 3.12. The form builder needs only the standard library.

```sh
python scripts/review_page.py --packet artifacts/packet.json --out artifacts/review.html
```

Here is a synthetic example of the input format.

```json
{"items":[{"id":"SYN-A","prompt":"A bird flew in.","criterion":"Show where the bird landed.","continuation":"It landed on a chair."}]}
```

Give each reviewer a separately shuffled packet with unique, opaque IDs. The builder keeps the input order and copies only those four fields. Check that the fields themselves contain no identifying metadata. Continuations may be empty. Send just the HTML under a neutral filename. Keep the identity mapping separate until all responses are frozen.

## Review and export

Open the saved file locally in a browser with JavaScript enabled. No server or internet connection is needed. Follow **How to rate**. Choose all four ratings, answer the cutoff question and give a brief reason. Use Tab and the arrow keys for keyboard scoring. **Skip** keeps a draft. **Next unfinished** returns to an incomplete story.

**Export JSON** downloads a snapshot of completed items as `neurocore-ratings.json`. A partial export omits all drafts. Check the completed count before submitting the final file. The export has the following shape, shown with synthetic values.

```json
{"ratings":[{"id":"SYN-A","fit":2,"coherence":2,"readability":2,"nonrepetition":2,"cutoff":false,"note":"The bird lands on a chair."}]}
```

The page makes no network requests. It saves drafts and ratings in browser storage for this packet when permitted. Local file storage varies by browser and path. If the status says **Memory only**, closing or reloading loses unsaved work. Export before closing. Use one private browser profile and tab per reviewer, avoid personal details, and choose **Clear progress** after confirming the final export on shared devices. Exported files remain on disk.

## Replicate this study

The separate `NeuroCore-Blind-Review.html` uses a fourth permutation of the same 108 continuations. To reproduce it, run the first command below. Give reviewers only the form. Opening the study results, code or mapping first can compromise blinding. After every rating has been recorded and the export saved, an analyst can use the second command. It checks that the file covers every item and prints arm-level means without changing any published evidence.

```sh
python scripts/review_page.py --packet reports/raw/sampling/blind/packet-external.json --out NeuroCore-Blind-Review.html
python scripts/score_external.py neurocore-ratings.json
```

Both scripts run with the Python standard library. The source release includes the scoring key for auditability. These procedures blind a cooperative reviewer and do not protect against deliberate lookup. A person who has seen the sample texts and their origins is no longer a blind reviewer. Avoid committing exports that could contain personal information.
