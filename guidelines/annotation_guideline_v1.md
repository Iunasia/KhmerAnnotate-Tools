# KhmerAnnotate Annotation Guideline v1

**Status:** v1, pre-pilot. To be revised to v2 after the pilot round (Section 9).

## 1. Overview

This guideline defines how named entities are annotated in the KhmerAnnotate corpus, a Khmer named entity recognition (NER) dataset built from VOA Khmer news. Annotators mark every mention of a person, location or organization name. The annotated data is used to train and evaluate Khmer NER models.

- **Data:** VOA Khmer sentences, pre-segmented into words. Annotation runs in two rounds: a 60-sentence pilot, then a 2,000-sentence main set.
- **Tool:** INCEpTION. Annotators select a span (the words that make up a name) and assign one label.
- **Scheme:** flat (non-nested), word-level NER, exported as IOB2 tags. `B-` marks the first word of a name, `I-` each following word of the same name, and `O` every word outside a name.
- **Consistency:** two annotators labeling the same sentence should produce the same result. Where these rules do not decide a case, annotators make a best guess and flag it (Section 8).

**Basis.** These rules follow the [Universal NER (UNER) annotation guidelines](https://www.universalner.org/guidelines/) (Mayhew et al., 2024), used for UNER v1 and retained for v2. Rules marked *(Khmer addition)* are project-specific and cover Khmer cases UNER does not address.

**Scope of v1.** This version covers the core rules and the most frequent cases. Gaps found during the pilot will be addressed in v2.

## 2. Entity types

The scheme has three labels. All other words are left unlabeled (`O`).

| Label | Definition | Examples |
|---|---|---|
| **PER** | Name of a person, Khmer or foreign, in Khmer or Latin script | ហ៊ុន ម៉ាណែត · កឹម សុខា · ត្រាំ · Mark Harmon |
| **LOC** | Name of a location: country, province, city, village, river, mountain, region, or a named building or site (temple, market, airport, hospital, road) | កម្ពុជា · ភ្នំពេញ · បាងកក · ថៃ · មេគង្គ · អង្គរវត្ត · ផ្សារធំថ្មី |
| **ORG** | Name of an organization: ministry, government body, political party, company, NGO, school, university, court, news outlet, international organization | ក្រសួងសុខាភិបាល · គណបក្សប្រជាជនកម្ពុជា · អាស៊ាន · អ.ស.ប. · VOA · ក្រុមហ៊ុន Nvidia |

**Named entity vs common noun.** A named entity refers to one specific, identifiable person, location or organization. A common noun can refer to any member of a class and is not labeled.

| Text | Label | Reason |
|---|---|---|
| រដ្ឋមន្ត្រី (minister) | O | Common noun: any minister |
| ហ៊ុន ម៉ាណែត | PER | One specific person |
| ខេត្ត (province) | O | Common noun: any province |
| កំពត | LOC | One specific province |

## 3. General rules

**3.1 Label every mention.** Each occurrence of a name is annotated, including repeated mentions within one sentence.

- [ហ៊ុន ម៉ាណែត]PER បានជួប [ស៊ី ជីនពីង]PER … [ហ៊ុន ម៉ាណែត]PER ក៏បាន…
- [អាស៊ាន]ORG … មេដឹកនាំ [អាស៊ាន]ORG ខ្លះ

**3.2 Span boundaries.** A span starts at the first word of the name and ends at its last word. Spaces inside the name are part of the span. Spaces, punctuation and quotation marks (« ») before or after the name are excluded.

- Correct: [ហ៊ុន ម៉ាណែត] · Incorrect: [ហ៊ុន] ម៉ាណែត (span too short)
- Correct: [Mark Harmon] បាន · Incorrect: [Mark Harmon បាន] (span too long)
- Correct: «[ភ្នំពេញ]» · Incorrect: [«ភ្នំពេញ»] (quotation marks included)

**3.3 One label per mention.** Each mention receives exactly one label. The label is decided per mention from its sentence, so the same name may receive different labels in different sentences (see 5.1).

- ទៅលេង [កម្ពុជា]LOC (a destination) · [កម្ពុជា]ORG បានប្រកាស… (the government acting)

**3.4 No nested entities.** When a name contains another name, only the outermost span is labeled (UNER).

- [សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ]ORG: ភ្នំពេញ is not labeled separately.
- [ធនាគារជាតិនៃកម្ពុជា]ORG: កម្ពុជា is not labeled separately.

**3.5 Numerals within names.** Numerals that are part of the name are included in the span (UNER).

- [ផ្លូវជាតិលេខ៥]LOC (National Road 5) · [G20]ORG

**3.6 Adjacent names.** Consecutive or coordinated names are annotated as separate spans, including when joined by និង (and) (UNER).

- [បាងកក]LOC ប្រទេស [ថៃ]LOC: two spans
- [កម្ពុជា]LOC និង [ថៃ]LOC: two spans

**3.7 Names split by segmentation.** The word segmenter may split one name into several tokens. Select all tokens of the name and assign a single label. If a token boundary makes a correct span impossible, label as closely as possible and record the case in the Bad splits sheet (Section 8).

- ហ៊ីល | ឡារី | គ្លីនតុន (Hillary Clinton) → one PER span

**3.8 Sentence-level context only.** Decide from the sentence alone; do not consult the source article. If the sentence is insufficient, make a best guess and flag it (Section 8).

## 4. Khmer-specific rules

**4.1 Titles and honorifics are excluded (UNER).** Titles such as លោក or ឯកឧត្តម express a form of address, not identity. Label only the personal name.

| Text | Span |
|---|---|
| លោក កឹម សុខា | កឹម សុខា → PER |
| សម្តេចតេជោ ហ៊ុន សែន | ហ៊ុន សែន → PER |
| លោកជំទាវ ឃួន សុដារី | ឃួន សុដារី → PER |
| នាយករដ្ឋមន្ត្រី ហ៊ុន ម៉ាណែត | ហ៊ុន ម៉ាណែត → PER |
| ឯកឧត្តម សុខ ចិន្ដាសោភា | សុខ ចិន្ដាសោភា → PER |
| ព្រះករុណា ព្រះបាទសម្តេចព្រះបរមនាថ នរោត្តម សីហមុនី | នរោត្តម សីហមុនី → PER |
| ប្រធានាធិបតី Donald Trump | Donald Trump → PER |
| លោកស្រី Janet Yellen | Janet Yellen → PER |

Common titles: លោក, លោកស្រី, អ្នកស្រី, កញ្ញា, ឯកឧត្តម, សម្តេច, សម្តេចតេជោ, លោកជំទាវ, ព្រះករុណា, បណ្ឌិត, វេជ្ជបណ្ឌិត, and role titles such as នាយករដ្ឋមន្ត្រី, រដ្ឋមន្ត្រី, ប្រធាន, អភិបាល.

**4.2 Location type words are excluded (Khmer addition).** Words such as ខេត្ត (province) or ប្រទេស (country) classify a location rather than name it. Label only the proper name.

| Text | Span |
|---|---|
| ប្រទេសថៃ | ថៃ → LOC |
| ខេត្តកំពង់ចាម | កំពង់ចាម → LOC |
| ទីក្រុងបាងកក | បាងកក → LOC |
| ក្រុងសៀមរាប | សៀមរាប → LOC |
| ស្រុកព្រៃនប់ | ព្រៃនប់ → LOC |
| ទីក្រុងវ៉ាស៊ីនតោន | វ៉ាស៊ីនតោន → LOC |
| ទន្លេមេគង្គ | មេគង្គ → LOC |

Excluded type words: ប្រទេស, ខេត្ត, ក្រុង, ទីក្រុង, ស្រុក, ខណ្ឌ, ឃុំ, សង្កាត់, ភូមិ, ទន្លេ.
**Exception:** the type word is retained when the name is not used without it, e.g. [ទន្លេសាប]LOC (Tonle Sap).

**4.3 Organization type words are included (Khmer addition).** In Khmer, the type word is normally part of an organization's official name. This is consistent with UNER, which includes "Co." and "Ltd." in company names.

| Text | Span |
|---|---|
| ក្រសួងសុខាភិបាល | whole → ORG |
| គណបក្សប្រជាជនកម្ពុជា | whole → ORG |
| ក្រុមហ៊ុន Nvidia | whole → ORG |
| អង្គការអូតង់ (NATO) | whole → ORG |
| ធនាគារជាតិនៃកម្ពុជា | whole → ORG |
| សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ | whole → ORG |
| តុលាការកំពូល | whole → ORG |

**4.4 Abbreviations and acronyms** are labeled as the entity they stand for: អ.ស.ប. (UN) → ORG · គ.ជ.ប. (NEC) → ORG · ASEAN / អាស៊ាន → ORG.

**4.5 Latin-script names** follow the same rules: Mark Harmon → PER · Melbourne → LOC · Reuters → ORG.

## 5. Ambiguous cases

### 5.1 LOC vs ORG

A name may refer to a place or, by metonymy (using a place name to mean the institution or people associated with it), to an organization (UNER). Decide by the role the name plays in the sentence:

- **LOC:** the name is used as a physical location: a destination, a setting, a position.
- **ORG:** the name is used as an actor: it announces, decides, signs, hires, sues or competes.

| Sentence | Label | Reason |
|---|---|---|
| ទៅលេង **កម្ពុជា** (visit Cambodia) | LOC | Destination |
| **កម្ពុជា** បានប្រកាស… (Cambodia announced…) | ORG | The government acting |
| អ្នកជំងឺត្រូវបាននាំទៅ **មន្ទីរពេទ្យកាល់ម៉ែត** (taken to Calmette Hospital) | LOC | Physical location |
| **មន្ទីរពេទ្យកាល់ម៉ែត** បានប្រកាស… (Calmette Hospital announced…) | ORG | The institution acting |
| ទៅដល់ **វិមានសន្តិភាព** (arrived at the Peace Palace) | LOC | Building |
| **វិមានសន្តិភាព** បានចេញសេចក្តីថ្លែងការណ៍ (the Peace Palace issued a statement) | ORG | The office acting |
| **ភ្នំពេញក្រោន** ឈ្នះ… (Phnom Penh Crown won) | ORG | Football club |

**Defaults (UNER)** when the sentence does not decide:

- Buildings and sites (temples, pagodas, markets, airports, stadiums, hospitals, hotels, roads) → **LOC**
- Schools, universities, courts, ministries, companies → **ORG**
- Countries and cities → **LOC**

Heuristic: if the entity had a Wikipedia article, would it describe a place or an organization?

### 5.2 Other cases

| Case | Rule | Examples |
|---|---|---|
| Generic "government" | The common noun is not labeled. The official name of a specific government body is ORG. | រដ្ឋាភិបាល → O · រាជរដ្ឋាភិបាលកម្ពុជា → ORG · រដ្ឋសភា (National Assembly) → ORG |
| Events (summits, elections, festivals) | The event is not labeled; names inside it are. | កិច្ចប្រជុំកំពូល[អាស៊ាន]ORG |
| Company vs product | The company is ORG; the product is not labeled. | ក្រុមហ៊ុន Apple → ORG · ទូរស័ព្ទ iPhone → O |
| Khmer Rouge | ORG | ខ្មែរក្រហម → ORG |
| News outlets | ORG, including VOA itself | VOA · វីអូអេ · Reuters → ORG |
| Names used as modifiers | A country or people name that only describes a type (language, cuisine, style) and does not refer to the place is not labeled. | ភាសាខ្មែរ (Khmer language) · ម្ហូបថៃ (Thai food) → O · contrast: ទៅប្រទេស[ថៃ]LOC |

Cases not resolved by the above: make a best guess and flag it (Section 8).

## 6. Out of scope

The following are not annotated in v1:

- **Pronouns and generic references:** គាត់, លោក (alone), ប្រជាពលរដ្ឋ, រដ្ឋាភិបាល, ក្រសួង (alone)
- **Titles and roles without a name:** នាយករដ្ឋមន្ត្រី, រដ្ឋមន្ត្រី, ចៅក្រម
- **Dates and times:** ខែវិច្ឆិកា, ឆ្នាំ២០១៩
- **Numerical expressions** (quantities, money, percentages): ២០ ភាគរយ, ១០០ ដុល្លារ
- **Nationalities, languages, religions:** ខ្មែរ, អាមេរិកាំង, ព្រះពុទ្ធសាសនា. UNER groups these under a separate OTHER category; v1 excludes them to keep a three-label scheme.
- **Laws, products, events, projects:** ច្បាប់ស្តីពី…, iPhone, ការបោះឆ្នោត
- **Directions and unnamed areas:** ភាគខាងជើង, តាមព្រំដែន

## 7. Worked examples

Notation: `[span]LABEL` marks an annotated span; all text outside brackets is `O`.

**Example 1: titles excluded (4.1)**

> សម្តេចមហាបវរធិបតី [ហ៊ុន ម៉ាណែត]PER បានជួបជាមួយ លោក [ចូ បៃដិន]PER

- សម្តេចមហាបវរធិបតី and លោក are titles and fall outside the spans.
- The internal space in each name is part of the span (3.2).
- IOB2 output: ហ៊ុន `B-PER` · ម៉ាណែត `I-PER` · ចូ `B-PER` · បៃដិន `I-PER`; all other words `O`.

**Example 2: organization type word included (4.3)**

> [ក្រសួងសុខាភិបាល]ORG បានប្រកាសថា…

- ក្រសួង (ministry) is part of the official name and is inside the span.
- ក្រសួង alone, without a name, is not labeled (Section 6).

**Example 3: location type word excluded (4.2)**

> ភ្លៀងធ្លាក់ខ្លាំងនៅខេត្ត[សៀមរាប]LOC

- ខេត្ត (province) classifies the location, so only សៀមរាប is labeled.
- Likewise: ប្រទេស[ថៃ]LOC, ក្រុង[ភ្នំពេញ]LOC.

**Example 4: no nested entities (3.4)**

> និស្សិតនៃ [សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ]ORG

- ភ្នំពេញ is a location name, but here it is part of the university's name. The full span is labeled once as ORG, with no inner LOC.

**Example 5: adjacent names (3.6)**

> កិច្ចប្រជុំរវាង [កម្ពុជា]LOC [ថៃ]LOC និង [ឡាវ]LOC

- Three countries, three separate spans; never one span across all of them.

**Example 6: same name, different labels (5.1)**

> អ្នកជំងឺត្រូវបានដឹកទៅ [មន្ទីរពេទ្យកាល់ម៉ែត]LOC

- The hospital is a physical destination → LOC (UNER default for buildings).

> [មន្ទីរពេទ្យកាល់ម៉ែត]ORG បានចេញសេចក្តីថ្លែងការណ៍

- The hospital acts as an institution (issuing a statement) → ORG.

**Example 7: uncertain case, guess and flag (Section 8)**

> …បានទៅលេង [ផ្សារធំថ្មី]LOC

- If it is unclear whether a phrase is a proper name or a description, assign the best-guess label and record the sentence in the Flags sheet for review by the guideline lead.

## 8. Annotation procedure

- **Independent annotation.** Do not view or discuss another annotator's labels for the same document. Agreement is only meaningful if each annotator applies the guideline independently.
- **Clarification questions** go to the shared team channel, not private messages, so every annotator receives the same answer.
- **Guess and flag.** Never leave a sentence unresolved. Assign a best-guess label, continue, and record the sentence ID with a short note in the **Flags** sheet (e.g. `main_07 s12: ផ្សារធំថ្មី — name or description?`).
- **Segmentation errors.** Where a token boundary prevents a correct span, label as closely as possible and record the case in the **Bad splits** sheet.
- **Timing (pilot only).** Record the time spent on each document, for planning the main round.
- **Completion.** Mark each document as finished in INCEpTION so it can be reviewed.

## 9. Open decisions for the v2 review

The choices below are provisional. After the 60-sentence pilot, the guideline lead reviews them against the pilot results and issues v2.

- **LOC vs ORG:** the role-in-sentence test (5.1) with UNER defaults. Review: inter-annotator agreement on these mentions.
- **Type words:** location type words excluded (4.2); organization type words included (4.3). Review: completeness of both word lists.
- **No OTHER label:** nationalities, languages, religions, laws, events and similar are left unlabeled. Review: whether this caused confusion or inconsistent spans.
- **Flags and Bad splits:** review the volume and causes of flagged sentences; recurring cases become new rules or examples.
- **Throughput:** use pilot timings to confirm the main-round allocation (40 documents of 50 sentences) is feasible.
