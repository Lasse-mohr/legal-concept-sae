"""T3: hand labels for the top-50 L12 / L19 legal-specific latents, written after reading
results/explore_top_latents/contexts_L{12,19}.md (from explore_top_latents.py).

Labels are a judgement on OUR contexts (firing token, ±12 tokens, catmeans profile, top firing tokens). Neuronpedia
labels were a second opinion only; `agrees_with_neuronpedia` is yes / partial / no.
"dense" below = fires on a large share of all sampled positions in some legal categories (catmeans > ~250/1000).

Output: results/explore_top_latents/labels.csv (+ label x layer counts printed).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.paths import results_dir

LABELS = ["surface/format", "legal vocabulary", "legal concept", "procedure/structure", "other"]
S, V, C, P, O = LABELS

# (layer, latent): (label, justification, agrees_with_neuronpedia)
H = {
    # ---------------- L19 ----------------
    (19, 5824): (C, "deontic obligation on a party: fires on 'shall'/'to'/'will' after the obligated subject ('Lessee shall', "
                    "'Each party will indemnify', 'ordered the applicants to pay'); weaker on non-legal 'shall' (C++ std, physics)", "yes"),
    (19, 5420): (C, "reference to a named body of rules: fires just before/inside its name ('provisions of the Electoral Code', "
                    "'applicable State law', 'the HOA rules', 'terms of service'); NP's elections topic is too narrow", "no"),
    (19, 909): (C, "giving notice: tokens leading into 'notice' across wording ('by giving ... written notice', '30 days notice', "
                   "'without notice'; patents 'without warning')", "yes"),
    (19, 2924): (C, "reasonableness / knowledge standard ('exercise of reasonable care', 'had reason to believe', 'reasonable "
                    "grounds', 'person of ordinary skill')", "no"),
    (19, 9346): (C, "legal characterisation of facts: whether conduct qualifies ('shall constitute grounds', 'did not establish "
                    "intent', 'could not be qualified as a search', 'constitutes a fair use', 'would this be considered neglect')", "no"),
    (19, 2087): (C, "authority / agency / power of attorney ('agent had authority', 'duly authorized', 'power of attorney', "
                    "'delegate functions')", "yes"),
    (19, 8518): (S, "dense legal-register detector (caselaw 818, contracts 828, patents 295 per 1000 positions); fires on ordinary "
                    "tokens throughout, no token or topic focus", "no"),
    (19, 11916): (P, "participle/noun that will be followed by a cross-reference ('report filed under paragraph', 'as required "
                     "under Article', 'approved by OSHA under Section')", "no"),
    (19, 7936): (S, "sentence-initial 'The' opening a provision after a heading/number ('Section 3. General. The Company')", "no"),
    (19, 13650): (C, "interpretation / construction of texts ('shall be interpreted', 'be construed', 'interpretation of'); also "
                     "fires on scientific 'interpreted as'", "yes"),
    (19, 2366): (O, "determiners/prepositions introducing the regulated object or class ('of an aircraft', 'on board a vessel', "
                    "'definition of a device'); coherent but neither a word nor a clear concept; NP's aviation topic is one case", "partial"),
    (19, 16173): (C, "validity / nullity ('declared null and void', 'held to be invalid', 'is valid', 'only the German text is "
                     "authentic', 'hold up in court')", "partial"),
    (19, 15545): (V, "nouns naming laws ('Geneva Convention', 'Social Security Act', 'Directive 92/43/EEC', 'statute', 'law')", "yes"),
    (19, 13790): (P, "cross-reference connective ('required under §', 'provided for in Article', 'pursuant to', 'in accordance "
                     "with')", "yes"),
    (19, 1847): (S, "clause-final punctuation and enumeration ')' in provisions ('(d)', 'writing.', 'made.')", "no"),
    (19, 5718): (P, "head nouns in exhaustive scope enumerations ('lenders or other creditors', 'fixtures and appliances', "
                    "'petroleum products'); top tokens are commas", "no"),
    (19, 6310): (S, "digits/letters inside citation parentheses ('Article 104(6)', 'section 305(e)(9)(D)')", "no"),
    (19, 6931): (S, "dense statutory-drafting register (statutes 760, regulation 736): paragraph markers, defined-term quotes, "
                    "'under', 'means'", "no"),
    (19, 238): (P, "litigation narrative about parties ('arrested the applicant', 'the petitioner', 'the respondent in appeal', "
                   "'as a party in such suit'); caselaw+ECHR", "partial"),
    (19, 3495): (P, "headings, tables of contents and section titles ('ARTICLE IV Conditions', 'Procedures for salary offset:', "
                    "'Article 7 Privileges and immunities')", "no"),
    (19, 16306): (C, "discretion ('in its sole discretion', 'at his/her discretion', 'up to the judge')", "yes"),
    (19, 12103): (P, "actor of a performative/enacting formula ('the Company and the Employee agree', 'THE EEA JOINT COMMITTEE, "
                     "Having regard', 'The parties hereby stipulate', 'is hereby incorporated')", "partial"),
    (19, 10800): (S, "clause separators ';' ':' before provisos ('...: Provided, That', '...; and it is further, Ordered')", "no"),
    (19, 6824): (S, "orthographic tokens (space before a number, possessive apostrophe, 'e.g.' dot, split years); low rates "
                    "everywhere (<= 39/1000)", "no"),
    (19, 12506): (C, "documentary proof / supporting documents ('bills of lading', 'receipts', 'health certificate', 'invoice', "
                     "'medical records')", "yes"),
    (19, 12012): (C, "the law as abstract authority ('due process of law', 'trouble with the law', 'rule of law', 'by operation of "
                     "law', 'as a matter of law'); best category lay_legal", "yes"),
    (19, 2375): (C, "consent/approval as a precondition ('without the consent of the Board', 'prior written approval', 'subject "
                    "to confirmation', 'IRB approved', 'informed consent')", "partial"),
    (19, 14823): (C, "violation / compliance ('has violated', 'violating company policy', 'ensure compliance with', 'failure to "
                     "comply')", "yes"),
    (19, 14700): (P, "formal requirements on the content of a filing/document ('Such notice shall state', 'The report shall be "
                     "accompanied', 'The claim shall be verified')", "partial"),
    (19, 216): (V, "'as amended' formula in citations ('Directive ..., as last amended by', 'as from time to time amended'); weakly "
                   "on non-legal 'alter/adjust'", "yes"),
    (19, 2672): (S, "official-document identifiers ('Ministerial Order 552/2003', 'of the European Parliament and of the "
                    "Council of [date]', 'Treasury Department Order 165-23')", "partial"),
    (19, 8857): (V, "Acts and enactment ('section 5 of act Aug. 13, 1914', 'Reauthorization Act of 1986', 'the legislature "
                    "enacted', 'passes laws'); dense in statutes (459)", "yes"),
    (19, 350): (C, "administrative rulemaking ('proposed guidance documents', 'adopt a final regulation', 'promulgate', 'issued "
                   "regulations', 'regulators'); NP's environmental topic is wrong", "no"),
    (19, 9024): (S, "whitespace/'§'/'Section' tokens inside section citations ('U.S.C. 40113', '§§ 300aa', 'RCW 81.112')", "yes"),
    (19, 15426): (V, "start of a named Act after 'of the'/'under the' ('section 47 of the 1861 Act', 'the Federal Advisory "
                     "Committee Act', 'the Computer Fraud and Abuse Act')", "no"),
    (19, 9259): (S, "US Code title numbers in citations ('12 U.S.C.', 'Title 29 of the CFR', '28 U.S.C. § 149')", "yes"),
    (19, 14853): (C, "entry into force / taking effect ('shall enter into force', 'take effect', 'became effective', 'resignation "
                     "to become effective'); also software 'properties take effect'", "yes"),
    (19, 15279): (C, "official authorisation instruments being obtained/issued ('get a restraining order', 'executed a warrant', "
                     "'grant him a building permit', 'state license')", "yes"),
    (19, 7029): (S, "date expressions in any genre ('before 1 February 2001', 'Post Date:', 'First aired May 4'); wikipedia/web "
                    "also high", "yes"),
    (19, 11255): (P, "execution/closing formulae ('Accepted and agreed this 22nd day', 'IN WITNESS WHEREOF ... hand', 'Done at "
                     "Brussels', 'IT IS SO ORDERED', 'Sincerely')", "no"),
    (19, 7901): (S, "session-law/Stat/FR/OJ citation numbers ('(Aug. 16, 1954, ch. 736, 68A Stat.)', '36 FR 13368', 'OJ L')", "yes"),
    (19, 1686): (P, "pointers to positions inside a text ('the second subparagraph is replaced', 'the preceding sentence', "
                    "'in first sentence', 'by deleting therefrom')", "partial"),
    (19, 8451): (S, "line break / opening quote / colon at a provision boundary ('HAVE DECIDED AS FOLLOWS:', '⏎(3)')", "no"),
    (19, 9365): (S, "dense US legal register: caselaw 396, statutes 428, regulation 264, contracts 401 but eu_law 9, echr 40; "
                    "ordinary tokens", "no"),
    (19, 13379): (C, "a law imposing a requirement ('the law requires', 'companies must pay', 'authorizes a rights holder to', "
                     "'requires that advance notice be given')", "partial"),
    (19, 9368): (C, "dispute-resolution forum ('submit any disputes', 'exclusive jurisdiction of the courts', 'small claims', "
                    "'arbitrator ... to settle', 'choice of forum')", "yes"),
    (19, 7956): (C, "being in violation/breach ('result in the violation', 'infringed the principle', 'in breach of your "
                    "contract', 'in arrears', 'in violation of Federal law')", "yes"),
    (19, 14391): (C, "holding/reserving a right ('reserves the right', 'have a right to lodge', 'waiver of his right to appeal', "
                     "'All rights reserved', 'has the ability to refuse')", "yes"),
    (19, 2355): (O, "an individual's conditional duty/eligibility ('would have to pay tolls', 'failure to leave Russia', 'unless "
                    "the Optionee is then an employee'); fires on pronouns/'to'; not clearly legal-specific", "partial"),
    (19, 1985): (S, "dense contracts-only genre detector (contracts 862, others <= 101): SEC-filing/securities language", "yes"),
    # ---------------- L12 ----------------
    (12, 3659): (C, "evaluative legal thresholds of degree ('substantial and unjustifiable risk', 'serious consequences', "
                    "'substantially justified', 'sincerely held', 'strong grounds')", "partial"),
    (12, 3021): (V, "names of statutes/instruments ('National Environmental Policy Act', 'Enforcement Act', 'TFEU', 'First "
                    "Amendment', 'CPLR')", "no"),
    (12, 7452): (V, "titles of office holders ('County Supervisor', 'Chief Executive Officer', 'Secretary of Defense', 'the "
                    "Commissioner'); also 'attending medical staff', 'Access Node'", "no"),
    (12, 16014): (S, "dense register (regulation 750, contracts 595, statutes 552); top contexts are possessive apostrophes, "
                     "spaces before numbers, 'i.e.'", "no"),
    (12, 12654): (S, "enumeration markers '(a)', '2.' opening a subsection", "no"),
    (12, 1857): (C, "execution/signing of an instrument ('to be executed by', 'signed the inspection record', 'Agreement should "
                    "be signed')", "yes"),
    (12, 6674): (V, "the word Act/legislation/statute in names of laws ('Armed Forces Act 1996', 'Railway Labor Act', 'the "
                    "legislature enacted')", "yes"),
    (12, 14885): (P, "preamble/enacting formulae ('does hereby certify:', 'THE EUROPEAN COMMISSION, Having regard', 'it appears "
                     "to the Court that', 'NOW, THEREFORE, in consideration'); also plant-patent 'botanically known as'", "no"),
    (12, 9015): (S, "section/article numbers in citations ('Article 48', 'section 7(f)', 'Social Services Law § 303')", "yes"),
    (12, 9917): (C, "doctrinal reasoning: interpretive canons, presumptions, balancing ('principles of contract interpretation', "
                    "'construed against the drafter', 'presumed', 'in favour of the accused', 'barred by the statute of frauds')", "no"),
    (12, 11955): (V, "nouns for legal instruments ('statutory instruments', 'implementing act', 'rules and regulations', 'This "
                     "Decision'); dense in statutes/eu_law; non-legal hits orthographic", "no"),
    (12, 3113): (C, "written consent/permission/authorisation ('advance, written permission', 'express written consent', "
                    "'prior authorisation', 'without your permission')", "yes"),
    (12, 10047): (O, "weak and mixed: legal mandates on regulated parties ('companies must pay', 'requires that') plus section-"
                     "heading nouns ('Risk committee requirement', 'Contracting out'); no single pattern", "partial"),
    (12, 9011): (C, "proof and argument in adjudication ('failed to establish', 'good cause shown', 'has demonstrated that', "
                    "'overcome the presumption', 'contends that')", "yes"),
    (12, 4320): (V, "nouns for document types ('complaint', 'management plan', 'Credit Agreement', 'indictment', 'police "
                    "report'); also 'thesis', 'White Paper', 'press release'", "yes"),
    (12, 9166): (S, "numbering of official acts ('Regulation (EU) 2017/2428 of', 'Order 552/2003', 'T.D. 8597', 'Decree "
                    "145116/2011'); NP's medical label is wrong", "no"),
    (12, 5344): (P, "cross-reference connective ('pursuant to', 'as required under §', 'in accordance with', 'as per')", "yes"),
    (12, 15411): (P, "litigation procedure ('motion practice', 'voluntary dismissal', 'written pleadings', 'discovery', 'file "
                     "its brief', 'leave to appeal')", "yes"),
    (12, 13326): (C, "adjudicative outcome ('Court ordered', 'jury convicted', 'ruled that', 'sentenced', 'found that'); also "
                     "sports anti-doping ruling", "yes"),
    (12, 5693): (C, "governing rules/terms instruments ('Rules of Procedure', 'USER AGREEMENT', 'ToS', 'Insider Trading Policy', "
                    "'Standard Terms and Conditions', 'fine prints')", "yes"),
    (12, 13196): (O, "'with respect to' in definitions, then scattered nouns ('Republic', 'vehicle', 'thereof'); no clear "
                     "pattern", "partial"),
    (12, 1660): (C, "legal effect / validity / competence ('had no right to amend', 'nullified', 'ineffective to transfer', "
                    "'invalid', 'no competence', 'do not constitute employment', 'null and void'); best lay_legal", "partial"),
    (12, 921): (S, "code abbreviations inside citations ('12 CFR', '4 NYCRR', 'U.S.C.', 'Ill. Rev. Stat.')", "no"),
    (12, 6918): (P, "attribution to an authorising source ('a right conferred on him by the Code', 'limits established by the "
                    "Constitution', 'duties prescribed by statutes', 'designated by the Secretary')", "yes"),
    (12, 9958): (S, "nested subdivision parentheses ('Article 17(3)(b)', '§ 309.11(a)(1)')", "yes"),
    (12, 6928): (C, "unilateral discretionary power ('reserves the right', 'in its sole discretion', 'may ... at any time', "
                    "'for any reason'); NP's privacy topic is wrong", "no"),
    (12, 9547): (O, "obtaining/attaching copies of documents ('obtain a copy of the Plan', 'Copies may be obtained', "
                    "'download', 'attached'); generic, not legal-specific", "partial"),
    (12, 10197): (V, "courts and their determinations in judicial-review narrative ('County Court imposed', 'district court "
                     "held', 'review a determination', 'final decision'); dense caselaw 300 / echr 245", "yes"),
    (12, 6079): (P, "self-reference to the governing instrument or its object ('under this contract', 'this subpart', 'the "
                    "Property', 'the Note'); dense contracts 321; non-legal hits orthographic", "no"),
    (12, 12600): (P, "items in exhaustive scope enumerations ('bus, taxicab, or limousine', 'oil, gas, or geothermal', 'salted "
                     "meats, cured meat products')", "no"),
    (12, 6062): (C, "compelled action / order to do something ('will need to leave', 'requiring them to vacate', 'order to go', "
                    "'compel them to answer', 'require by subpoena the production'); best lay_legal", "yes"),
    (12, 1392): (P, "references to wording/units of a text ('removing the reference', 'decretal paragraph', 'The first "
                    "paragraph is hereby amended', 'inserted sentence', 'The wording')", "no"),
    (12, 2782): (P, "parties' submissions and views in proceedings ('The prosecution urges', 'Secretary of State submitted', "
                    "'make known its views', 'observations in defence', 'recommendations')", "partial"),
    (12, 9779): (C, "approval/review by an authority ('for approval and signature', 'approval by the shareholders', "
                    "'administrative review', 'consent of the European Parliament', 'final vote')", "yes"),
    (12, 14507): (V, "'applicable/relevant law' phrase ('in compliance with applicable law', 'required by law', 'other relevant "
                     "international law', 'housing codes')", "yes"),
    (12, 14814): (C, "relief from a rule: exemption/waiver/derogation/leniency/pardon/variance, many different words", "yes"),
    (12, 2211): (P, "general/boilerplate provisions ('Severability', 'Nothing in this section may be construed', 'limited "
                    "solely to money damages', 'shall be read as references')", "partial"),
    (12, 11167): (C, "proposed/pending instruments ('draft resolution', 'the bill', 'proposed changes', 'motion', 'Proposed "
                     "Stock Purchase Agreement'); also 'manuscript', 'proposal'", "yes"),
    (12, 13967): (O, "dense in eu_law/contracts/regulation but very weak activations (<= 14) with no coherent context pattern", "no"),
    (12, 1930): (C, "case law / precedent as authority ('The Court of Appeals stated', 'case law', 'opinion of the JAG', "
                    "'House of Lords in Harrow v Qazi', 'held')", "yes"),
    (12, 14956): (C, "adjudicator role ('Supreme Court ... J.', 'Regional Court', 'the judge', 'hearing examiner'); also "
                     "sports 'referee'/'ref'", "partial"),
    (12, 3155): (S, "case captions and party names ('WANGEN, a minor', 'CYTACKA AND OTHERS v. LITHUANIA', 'et al.', 'v.')", "yes"),
    (12, 11302): (S, "dense caselaw register (caselaw 336, echr 124); top contexts are apostrophes, years, section spaces", "partial"),
    (12, 8436): (C, "recourse/protection against a party ('escalate a complaint', 'may complain to the Council', 'protected "
                    "under the ATOL scheme', 'Ombudsman', 'protections against discrimination')", "yes"),
    (12, 9233): (V, "the word application/apply/petition/request ('submits an application', 'upon application by a parent'); "
                    "also 'applied to every drama school', 'apply for the scholarship'", "yes"),
    (12, 2638): (P, "procedural default / timeliness ('not preserved for appellate review', 'had not raised the complaint', "
                    "'failure to raise its objection', 'out of time', 'within 30 days')", "partial"),
    (12, 7200): (O, "weak, mixed: tax-style classification of payments and uses ('payments ... which are considered', 'when "
                    "used for', 'passive owner'); no single pattern", "partial"),
    (12, 5997): (C, "prohibition/restriction ('prohibit the marketing', 'ban on leaving the country', 'moratorium on all "
                    "applications', 'may not be used to fish'); some noise ('for all purposes')", "yes"),
    (12, 4334): (C, "duty, breach and liability ('warranty of habitability', 'technical breach', 'in default', 'reasonable care', "
                    "'negligently', 'material misrepresentation'); contracts + lay_legal", "partial"),
    (12, 1866): (S, "calendar dates, mostly effective dates ('as from 1 January 2013', 'take effect July 1, 1936')", "yes"),
}


def main():
    out = results_dir("explore_top_latents")
    top = pd.read_csv(out / "top_latents.csv")
    rows = []
    for r in top.itertuples():
        label, just, agree = H[(r.layer, r.latent)]
        assert label in LABELS and agree in ("yes", "partial", "no")
        rows.append({"layer": r.layer, "latent": r.latent, "auroc": round(r.auroc, 4), "label": label,
                     "justification": just, "neuronpedia": r.neuronpedia, "agrees_with_neuronpedia": agree})
    assert len(rows) == len(H) == 100, (len(rows), len(H))
    df = pd.DataFrame(rows)
    df.to_csv(out / "labels.csv", index=False)
    tab = pd.crosstab(df.label, df.layer, margins=True).reindex(LABELS + ["All"])
    print(tab.to_string())
    print(pd.crosstab(df.agrees_with_neuronpedia, df.layer, margins=True).to_string())
    print(df.groupby(["layer", "label"]).auroc.mean().round(3).unstack(0).to_string())


if __name__ == "__main__":
    main()
