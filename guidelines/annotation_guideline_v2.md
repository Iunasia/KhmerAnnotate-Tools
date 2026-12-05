# KhmerAnnotate Annotation Guideline v2

**Status:** v2, after the pilot round. Use this version for main labelling. Changes from v1 are listed in Section 9.

## 1. Overview

This guideline defines how named entities are annotated in the KhmerAnnotate corpus, a Khmer named entity recognition (NER) dataset built from VOA Khmer news. Annotators mark every mention of a person, location or organization name. The annotated data is used to train and evaluate Khmer NER models.

- **Data:** VOA Khmer sentences, pre-segmented into words: a 60-sentence pilot (done) and a 2,000-sentence main set in 40 files of 50 sentences.
- **Tool:** INCEpTION. Annotators select a span (the words that make up a name) and assign one label. Shortcut keys: `1` = PER, `2` = LOC, `3` = ORG.
- **Scheme:** flat (non-nested), word-level NER, exported as IOB2 tags. `B-` marks the first word of a name, `I-` each following word of the same name, and `O` every word outside a name.
- **Consistency:** two annotators labeling the same sentence should produce the same result. Where these rules do not decide a case, annotators make a best guess and move on (Section 8).

**Basis.** These rules follow the [Universal NER (UNER) annotation guidelines](https://www.universalner.org/guidelines/) (Mayhew et al., 2024). Rules marked *(Khmer addition)* or *(project decision)* are specific to this project.

## 2. Entity types

The scheme has three labels. All other words are left unlabeled (`O`).

| Label | Definition | Examples |
|---|---|---|
| **PER** | Name of a person, Khmer or foreign, in Khmer or Latin script | ហ៊ុន ម៉ាណែត · កឹម សុខា · ត្រាំ · Mark Harmon |
| **LOC** | Name of a place: country, province, city, village, river, mountain, region, or a named building or site (temple, market, airport, hospital, road, palace) | កម្ពុជា · ភ្នំពេញ · បាងកក · ថៃ · មេគង្គ · អង្គរវត្ត · ផ្សារធំថ្មី |
| **ORG** | Name of an organization: ministry, named government body, parliament or senate, political party, company, NGO, school, university, court, news outlet, sports club, international organization | ក្រសួងសុខាភិបាល · គណបក្សប្រជាជនកម្ពុជា · អាស៊ាន · អ.ស.ប. · VOA · ក្រុមហ៊ុន Nvidia |

**Named entity vs common noun.** A named entity refers to one specific, identifiable person, location or organization. A common noun can refer to any member of a class and is not labeled.

| Text | Label | Reason |
|---|---|---|
| រដ្ឋមន្ត្រី (minister) | O | Common noun: any minister |
| ហ៊ុន ម៉ាណែត | PER | One specific person |
| ខេត្ត (province) | O | Common noun: any province |
| កំពត | LOC | One specific province |

**Label by what it is, not by what it does (project decision).** A country, city or other place is **always LOC**, even when the sentence says it votes, decides, announces or acts. An organization is always ORG. The same name therefore gets the same label in every sentence.

## 3. General rules

**3.1 Label every mention.** Each occurrence of a name is annotated, including repeated mentions within one sentence.

- [ហ៊ុន ម៉ាណែត]PER បានជួប [ស៊ី ជីនពីង]PER … [ហ៊ុន ម៉ាណែត]PER ក៏បាន…
- [អាស៊ាន]ORG … មេដឹកនាំ [អាស៊ាន]ORG ខ្លះ

**3.2 Span boundaries.** A span starts at the first word of the name and ends at its last word. Spaces inside the name are part of the span. Spaces, punctuation, brackets ( ) and quotation marks (« ») before or after the name are excluded.

- Correct: [ហ៊ុន ម៉ាណែត] · Incorrect: [ហ៊ុន] ម៉ាណែត (span too short)
- Correct: [Mark Harmon] បាន · Incorrect: [Mark Harmon បាន] (span too long)
- Correct: «[ភ្នំពេញ]» · Incorrect: [«ភ្នំពេញ»] (quotation marks included)
- Correct: ( [CNRP] ) · Incorrect: [( CNRP )] (brackets included)

**3.3 One label per mention.** Each mention receives exactly one label: PER, LOC or ORG, never two.

**3.4 No nested entities.** When a name contains another name, only the outermost span is labeled (UNER).

- [សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ]ORG: ភ្នំពេញ is not labeled separately.
- [ធនាគារជាតិនៃកម្ពុជា]ORG: កម្ពុជា is not labeled separately.

**3.5 Numerals within names.** Numerals that are part of the name are included in the span (UNER).

- [ផ្លូវជាតិលេខ៥]LOC (National Road 5) · [G20]ORG

**3.6 Adjacent names.** Consecutive or coordinated names are annotated as separate spans, including when joined by និង (and) (UNER).

- [បាងកក]LOC ប្រទេស [ថៃ]LOC: two spans
- [កម្ពុជា]LOC និង [ថៃ]LOC: two spans

**3.7 Names split by segmentation.** The word segmenter may split one name into several tokens. Select all tokens of the name and assign a single label. INCEpTION snaps a selection to whole words, so check the highlight before choosing a label. If a token boundary makes a correct span impossible, label as closely as possible and move on.

- ហ៊ីល | ឡារី | គ្លីនតុន (Hillary Clinton) → one PER span

**3.8 Sentence-level context only.** Decide from the sentence alone; do not consult the source article. If the sentence is insufficient, make a best guess and move on (Section 8).

## 4. Khmer-specific rules

**4.1 Titles, honorifics and roles are excluded (UNER).** Titles such as លោក or ឯកឧត្តម express a form of address, not identity. Label only the personal name.

| Text | Span |
|---|---|
| លោក កឹម សុខា | កឹម សុខា → PER |
| សម្តេចតេជោ ហ៊ុន សែន | ហ៊ុន សែន → PER |
| លោកជំទាវ ឃួន សុដារី | ឃួន សុដារី → PER |
| នាយករដ្ឋមន្ត្រី ហ៊ុន ម៉ាណែត | ហ៊ុន ម៉ាណែត → PER |
| ព្រះតេជគុណ សឺន ហាយ | សឺន ហាយ → PER |
| ប្រធានាធិបតី Donald Trump | Donald Trump → PER |
| លោកស្រី Janet Yellen | Janet Yellen → PER |

Common titles: លោក, លោកស្រី, អ្នកស្រី, កញ្ញា, ឯកឧត្តម, សម្តេច, សម្តេចតេជោ, លោកជំទាវ, ព្រះករុណា, ព្រះតេជគុណ, បណ្ឌិត, វេជ្ជបណ្ឌិត, and role titles such as នាយករដ្ឋមន្ត្រី, រដ្ឋមន្ត្រី, ប្រធាន, អភិបាល, អ្នកនាំពាក្យ, ឯកអគ្គរដ្ឋទូត.

**4.2 Location type words are excluded (Khmer addition).** Words such as ខេត្ត (province) or ប្រទេស (country) classify a location rather than name it. Label only the proper name.

| Text | Span |
|---|---|
| ប្រទេសថៃ | ថៃ → LOC |
| ខេត្តកំពង់ចាម | កំពង់ចាម → LOC |
| ទីក្រុងម៉ូស្គូ | ម៉ូស្គូ → LOC |
| ក្រុងសៀមរាប | សៀមរាប → LOC |
| ស្រុកព្រៃនប់ | ព្រៃនប់ → LOC |
| ទន្លេមេគង្គ | មេគង្គ → LOC |

Excluded type words: ប្រទេស, ខេត្ត, ក្រុង, ទីក្រុង, រាជធានី, ស្រុក, ខណ្ឌ, ឃុំ, សង្កាត់, ភូមិ, ទន្លេ. **Exception:** the type word is retained when the name is not used without it, e.g. [ទន្លេសាប]LOC (Tonle Sap). Words that are part of a country's own name stay inside: [សហរដ្ឋអាមេរិក]LOC (United States).

**4.3 Organization type words are included (Khmer addition).** In Khmer, the type word is normally part of an organization's official name. This is consistent with UNER, which includes "Co." and "Ltd." in company names.

| Text | Span |
|---|---|
| ក្រសួងសុខាភិបាល | whole → ORG |
| គណបក្សប្រជាជនកម្ពុជា | whole → ORG |
| ក្រុមហ៊ុន OCIC | whole → ORG |
| អង្គការអូតង់ (NATO) | whole → ORG |
| ធនាគារជាតិនៃកម្ពុជា | whole → ORG |
| តុលាការកំពូល | whole → ORG |

**4.4 Abbreviations and acronyms** are labeled as the entity they stand for: អ.ស.ប. (UN) → ORG · គ.ជ.ប. (NEC) → ORG · ASEAN / អាស៊ាន → ORG.

**4.5 Latin-script names** follow the same rules: Mark Harmon → PER · Melbourne → LOC · Reuters → ORG.

**4.6 A name and its translation or acronym are two spans (project decision).** When a Khmer name is followed by its English name or acronym, label each separately and keep brackets outside.

- [គណបក្សសង្គ្រោះជាតិ]ORG ( [CNRP]ORG )
- [អង្គការសម្រាប់កិច្ចសហប្រតិបត្តិការសុវត្ថិភាពនៅអឺរ៉ុប]ORG [OSCE]ORG
- [អីរី កានីកូ]PER ( [Eri Kaneko]PER )

**4.7 A description before a name is not part of it (project decision).** If the Khmer words before an English name only describe what kind of organization it is, label only the name. Label the Khmer words too only if they name one specific organization on their own.

- ក្រុមអង្គការការពារសិទ្ធិមនុស្សអន្តរជាតិ [The Observatory]ORG ("an international human rights group, The Observatory")
- អង្គការជនភៀសខ្លួន [Refugees International]ORG ("the refugee organization Refugees International")

**Exception: the Khmer word translates part of the real name.** If the organization's real name contains that word (Council, Party, Ministry…), it is a type word and stays inside the span (4.3): [ក្រុមប្រឹក្សា ACC]ORG, because ACC is the American Chemistry *Council*. Test: does the word appear in the organization's full name? Yes → include it. No → it is only a description → leave it out.

**4.8 "Of X" inside an organization name (project decision).** If "of X" is part of the organization's official name (it would appear on the organization's own logo or letterhead), it stays inside the ORG span. If it only tells the reader which country the organization belongs to, it is a separate LOC span.

- [ធនាគារជាតិនៃកម្ពុជា]ORG (National Bank of Cambodia): one span
- [ក្រសួងអភិវឌ្ឍសង្គម និងសន្តិសុខប្រជាពលរដ្ឋ]ORG របស់ប្រទេស[ថៃ]LOC (Thailand's ministry): two spans

When unsure, use two spans.

## 5. Ambiguous cases

### 5.1 Country and city names in any position (project decision)

**A country or city name is LOC wherever it appears:** as the subject of a sentence, next to a title, inside a longer phrase, or after "of". Only two exceptions:

1. It is part of an organization's official name (4.8, 3.4): it stays inside the ORG span.
2. It is part of a currency, language or nationality word: no label.

| Text | Label | Reason |
|---|---|---|
| ប្រទេស[រុស្ស៊ី]LOC … [បេឡារុស្ស]LOC [ស៊ីរី]LOC [កូរ៉េខាងជើង]LOC និង[អេរីទ្រា]LOC បានប្រឆាំង (opposed the resolution) | LOC | Countries are LOC even when they vote or act |
| ថ្កោលទោសទីក្រុង[ម៉ូស្គូ]LOC (condemning Moscow) | LOC | City used for its government is still LOC |
| ឯកអគ្គរដ្ឋទូត[សហរដ្ឋអាមេរិក]LOC (US ambassador) | LOC | Country next to a title; the title is not labeled |
| ប្រធានាធិបតី[អាមេរិក]LOC (US president) | LOC | Same |
| អាជ្ញាធរ[កម្ពុជា]LOC និង[វៀតណាម]LOC (Cambodian and Vietnamese authorities) | LOC | "Authorities" is a common noun |
| រដ្ឋាភិបាលក្រុង[ប៉េកាំង]LOC (the Beijing government) | LOC | "Government" alone is a common noun |
| ពលរដ្ឋ[កម្ពុជា]LOC (Cambodian citizens) · ដែនទឹក[កម្ពុជា]LOC (Cambodian waters) | LOC | Name inside a phrase still refers to the country |
| ក្រមព្រហ្មទណ្ឌ[ថៃ]LOC (Thai Criminal Code) | LOC | Laws get no label, but the country inside does |
| សន្ធិសញ្ញាទីក្រុង[ប៉ារីស]LOC (the Paris treaty) | LOC | Treaties get no label, but the city inside does |
| ក្រុមហ៊ុន[ជប៉ុន]LOC (Japanese companies) | LOC | Generic "companies" + country |
| ដុល្លារសហរដ្ឋអាមេរិក (US dollars) · ភាសាខ្មែរ · ជនជាតិចិន · សញ្ជាតិអាមេរិកាំង · ម្ហូបថៃ | O | Currency, language, nationality or style word |

### 5.2 Buildings, sites and organizations

Label by type, not by what the sentence says the name does:

- Buildings and sites (temples, pagodas, markets, airports, stadiums, hospitals, hotels, roads, palaces) → **LOC**, e.g. [មន្ទីរពេទ្យកាល់ម៉ែត]LOC, [វិមានសន្តិភាព]LOC.
- Schools, universities, courts, ministries, companies, parties, sports clubs → **ORG**, e.g. [ភ្នំពេញក្រោន]ORG (Phnom Penh Crown).

Heuristic: if the entity had a Wikipedia article, would it describe a place or an organization?

### 5.3 Other cases

| Case | Rule | Examples |
|---|---|---|
| Government | The common noun is not labeled. Only the full official name of a government is ORG. | រដ្ឋាភិបាល → O · រដ្ឋាភិបាល[កម្ពុជា]LOC · [រាជរដ្ឋាភិបាលកម្ពុជា]ORG |
| National parliament or senate | A specific country's parliament or senate is ORG. | [សភា]ORG (Congress) · [រដ្ឋសភា]ORG · [ព្រឹទ្ធសភា]ORG |
| A type of body, not one body | Not labeled. | ក្រុមប្រឹក្សាឃុំសង្កាត់ (commune councils) → O |
| Events (summits, elections, festivals) | The event is not labeled; names inside it are. | កិច្ចប្រជុំកំពូល[អាស៊ាន]ORG |
| Company vs product | The company is ORG; the product is not labeled. | ក្រុមហ៊ុន Apple → ORG · ទូរស័ព្ទ iPhone → O |
| Khmer Rouge | Always ORG, also in "Khmer Rouge leaders". | អតីតមេដឹកនាំ[ខ្មែរក្រហម]ORG |
| News outlets | ORG, including VOA itself | VOA · វីអូអេ · Reuters → ORG |
| Role + organization | Label only the organization, not the role. | សហចៅក្រមស៊ើបអង្កេត[អ.ស.ប.]ORG · អ្នកនាំពាក្យ[អ.ស.ប]ORG |
| A generic word before a building name | Not part of the name unless the whole phrase is the name. | ព្រះវិហារ Cathedral (the cathedral) → O |

Cases not resolved by the above: make a best guess and move on (Section 8).

## 6. Never label these

- **Pronouns and generic references:** គាត់, យើង (we), ខ្ញុំ, លោក (alone), ប្រជាពលរដ្ឋ, ជនរងគ្រោះ (victims), អ្នករិះគន់ (critics), អង្គការក្រៅរដ្ឋាភិបាល (NGOs), ក្រុមហ៊ុន (alone), ក្រសួង (alone), រដ្ឋាភិបាល (alone), អាជ្ញាធរ (alone), អន្តរជាតិ (the international community)
- **Titles and roles without a name:** នាយករដ្ឋមន្ត្រី, រដ្ឋមន្ត្រី, ចៅក្រម, ព្រះសង្ឃ (monk), ឯកអគ្គរដ្ឋទូត (ambassador). Label only the names inside a role phrase (5.1).
- **Abstract nouns:** បរិស្ថាន (environment), សេដ្ឋកិច្ច, នយោបាយ
- **Dates and times:** ខែវិច្ឆិកា, ឆ្នាំ២០១៩
- **Numerical expressions** (quantities, money, percentages): ២០ ភាគរយ, ១០០ ដុល្លារ
- **Nationalities, languages, religions:** ខ្មែរ, អាមេរិកាំង, ព្រះពុទ្ធសាសនា
- **Laws, treaties, products, events, projects:** ច្បាប់ស្តីពី…, iPhone, ការបោះឆ្នោត (names inside them are still labeled)
- **Directions and unnamed areas:** ភាគខាងជើង, តាមព្រំដែន

## 7. Worked examples

Notation: `[span]LABEL` marks an annotated span; all text outside brackets is `O`. Examples 6 to 10 come from the pilot.

**Example 1: titles excluded (4.1)**

> សម្តេចមហាបវរធិបតី [ហ៊ុន ម៉ាណែត]PER បានជួបជាមួយ លោក [ចូ បៃដិន]PER

- IOB2 output: ហ៊ុន `B-PER` · ម៉ាណែត `I-PER` · ចូ `B-PER` · បៃដិន `I-PER`; all other words `O`.

**Example 2: organization type word included (4.3)**

> [ក្រសួងសុខាភិបាល]ORG បានប្រកាសថា…

**Example 3: location type word excluded (4.2)**

> ភ្លៀងធ្លាក់ខ្លាំងនៅខេត្ត[សៀមរាប]LOC

**Example 4: no nested entities (3.4)**

> និស្សិតនៃ [សាកលវិទ្យាល័យភូមិន្ទភ្នំពេញ]ORG

**Example 5: adjacent names (3.6)**

> កិច្ចប្រជុំរវាង [កម្ពុជា]LOC [ថៃ]LOC និង [ឡាវ]LOC

**Example 6: countries that act are still LOC (5.1)**

> …ថ្កោលទោសទីក្រុង[ម៉ូស្គូ]LOC … បានប្រឆាំង … ប្រទេស[រុស្ស៊ី]LOC … [បេឡារុស្ស]LOC [ស៊ីរី]LOC [កូរ៉េខាងជើង]LOC និង[អេរីទ្រា]LOC។

- The pilot annotators split on this sentence (LOC vs ORG). Under v2 every country here is LOC, and ទីក្រុង and ប្រទេស stay outside the spans.

**Example 7: organization + its country (4.8)**

> [ក្រសួងអភិវឌ្ឍសង្គម និងសន្តិសុខប្រជាពលរដ្ឋ]ORG របស់ប្រទេស[ថៃ]LOC …

- The ministry is ORG; "of Thailand" only says whose ministry it is, so ថៃ is a separate LOC span.

**Example 8: organization, person and translation (4.6, 5.3)**

> អ្នកនាំពាក្យ[អ.ស.ប]ORG [អីរី កានីកូ]PER ( [Eri Kaneko]PER ) …

- The role word អ្នកនាំពាក្យ is not labeled. The Khmer and English spellings of the name are two spans; brackets stay outside.

**Example 9: description + English name (4.7)**

> ក្រុមអង្គការការពារសិទ្ធិមនុស្សអន្តរជាតិ [The Observatory]ORG … [រាជរដ្ឋាភិបាលកម្ពុជា]ORG …

- Only the actual name is labeled. The full official name of the government is ORG.

**Example 10: names inside phrases (5.1)**

> …ដឹកជនជាតិចិន … ដែនទឹក[កម្ពុជា]LOC … អាជ្ញាធរ[កម្ពុជា]LOC និង[វៀតណាម]LOC …

- ជនជាតិចិន (Chinese nationals) is a nationality word: no label. Cambodia in "Cambodian waters" and both countries in "authorities" are LOC.

**Example 11: uncertain case, guess and move on (Section 8)**

> …បានទៅលេង [ផ្សារធំថ្មី]LOC

- If it is unclear whether a phrase is a proper name or a description, assign the best-guess label and move on.

## 8. Annotation procedure

- **Warm-up first.** Label the first 10 sentences of your first file, send "first 10 done" in the team chat, and wait for a quick check from the project lead or guideline lead before continuing. Corrections are posted in the group chat so everyone learns from them.
- **Only your own files.** Label the files listed for you in the assignment table. Labels are private per person, so double-labeled files stay independent.
- **Independent annotation.** Do not view or discuss another annotator's labels for the same document.
- **Translation is allowed; label advice is not.** You may translate a sentence or look up what a name refers to. You may not ask a teammate or an AI tool which label to use.
- **Never leave a sentence blank.** Label the names you are sure of, make a best guess for the rest, and move on.
- **Segmentation errors.** Where a token boundary prevents a correct span, label as closely as possible and move on.
- **Questions** that block you can go to the shared team channel, so everyone gets the same answer.
- **Completion.** Mark each document as finished (✔) in INCEpTION and send a short "done" message at the end of each day.
- **Quality checks happen after export, not during labelling:** the label checker runs on all files, agreement is measured on the four double-labeled files (37–40), and the guideline lead curates the disagreements.

## 9. Changes from v1 and pilot results

**Pilot.** Two annotators labeled the same 60 sentences independently. Span-level F1 was 0.64 (PER 0.86, LOC 0.58, ORG 0.51); token-level Cohen's κ was 0.76. Most disagreements fell into five patterns, each now covered by a rule:

| Pilot pattern | Disagreements | v2 change |
|---|---|---|
| Country or city: LOC or ORG? | 13 | Places are always LOC; label by type, not role (2, 5.1, 5.2) |
| Generic nouns, pronouns, roles | 13 | Expanded never-label list (6) |
| Name inside a larger phrase | 9 | Country/city names are LOC in any position, with two exceptions (5.1) |
| Long ORG names, acronyms, translations | 14 | Name + translation/acronym = two spans; descriptions excluded; "of X" rule (4.6–4.8) |
| Named body or generic word | 4 | Government, parliament, senate, councils (5.3) |
| Individual slips | 10 | Warm-up round; never leave a sentence blank (8) |

**Note for the report:** the second pilot annotator was the project lead. Choosing "label by type" over v1's role test trades some semantic detail (a country acting as a government) for consistency across six annotators.
