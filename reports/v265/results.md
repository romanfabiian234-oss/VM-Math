# V264–V265: detecting when the same geometry diagram asks for a different value

The [original Inter-GPS Geometry3K release](https://github.com/lupantech/InterGPS/tree/99e6b5293c7bb4a5eaf2a370e6b213c79ab33ebb) was read as pinned data; no solver or model code was run. The audit considered 2,101 TRAIN and 300 validation questions, not official TEST. A candidate required matching author annotation IDs, exactly one named angle or segment in the text-side request, an exact rational multiple-choice key, at least one other named numeric measurement in the author diagram that was not the requested measurement, and an identical diagram PNG within each candidate pair. Both questions had to request the same kind of measurement but have distinct named targets and distinct gold values. The audit verifies annotation consistency and scope, not theorem execution or visual perception.

V264's conservative source matcher only accepted a chapter PDF followed by a page number. V265 normalized explicit textbook/chapter IDs, joining alternate punctuation, spacing and publisher descriptions without changing any equation, target or numeric gates. This resolved the source for all inspected questions.

| Measure | TRAIN | Validation |
|---|---:|---:|
| Exact named numeric angle or segment query | 544 | 76 |
| Non-target numeric diagram measurements available | 224 | 32 |
| Matched diagram groups, different named target and answer | 19 | 1 |
| Distinct matched question pairs | 32 | 1 |

Validation shares a textbook chapter with TRAIN on **300/300** questions, a byte-identical diagram on **87/300**, and a normalized identical question string on **161/300**. Exact question reuse is not necessarily a duplicate problem: the same text can accompany a different diagram. Chapter-level independence did not hold, and even a new chapter split would start with only 20 qualifying diagram groups total. No model was trained or scored.

The [University of Waterloo CEMC](https://cemc.uwaterloo.ca/copyright) materials are under CC BY-NC 4.0; these were not downloaded or used for the project. For geometry, a useful next gate is a licensed distinct source with verifiable theorem/program traces, plain data files, and independently held diagram and source roots. Do not load untrusted pickle files or reuse the official split as a claim of chapter independence. A formal-facts-only pilot would test mathematical reasoning given author facts, not understanding the picture.
