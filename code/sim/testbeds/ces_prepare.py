"""Prepare the CES 2024 survey testbed (revision 2026-12, TODO.md 9.5).

Input: the Cooperative Election Study Common Content 2024 (Harvard Dataverse, doi:10.7910/DVN/X11EP6,
CC0), file `CCES24_Common_OUTPUT_vv_topost_final.csv`. Output, read by the generic survey loader
(`testbeds/opinionqa.py`) through `configs/ces2024_spec.yaml`:

  ces2024_prepared.csv   one row per respondent who calls themself a Democrat, Republican or Independent
                         (pid3 1-3): the group, thirteen persona traits as text, and the 36 binary
                         support/oppose items as "Support" / "Oppose" (blank if skipped);
  item_ranking.csv       every item's support rate per group and overall, its range across the
                         groups, and whether it passes the selection rule below.

Mapping to the decision problem (methodology section 6): respondent -> "organisation", party x race
group -> stakeholder group, support/oppose item -> binary proposal (support = adopt; sigma 1 / 0).

Groups: party identification (pid3: Democrat / Republican / Independent) x race ("white non-Hispanic":
race = White and hispanic = No; everyone else is "other race or ethnicity"). Six groups.

Item selection (the 18 proposals; recorded here so that the choice is reproducible): drop items on
which the three-party sample is near-unanimous (overall support outside [0.15, 0.85]), then keep the 18
with the largest range of support across the six groups. The rule uses the full sample, not a pilot,
so it does not interact with any method's pilot; it is a choice of contested questions, as a
consultation would make.

Code labels follow the CES 2024 guide (`CES_2024_GUIDE_vv.pdf`); every label below was checked
against the guide's marginal counts on 2026-12-04.

  python -m sim ces-prepare --raw data/raw/ces2024/CCES24_Common_OUTPUT_vv_topost_final.csv
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

SURVEY_YEAR = 2024

STEM_GUNS = "On the issue of gun regulation, do you support or oppose a proposal that would do the following?"
STEM_IMMIG = ("What do you think the U.S. government should do about immigration? Do you support or oppose "
              "each of the following?")
STEM_ABORT = "On the topic of abortion, do you support or oppose each of the following proposals?"
STEM_PROP = "Do you support or oppose each of the following proposals?"
STEM_BILLS = "Do you support or oppose each of the following bills before Congress?"

# column -> (question stem, item text). CC24_323f is the sixth item of the CC24_328 grid (student
# loans) despite its name: its counts (34,482 / 25,507) are those the guide prints for that item.
ITEMS = {
    "CC24_321a": (STEM_GUNS, "Ban assault rifles."),
    "CC24_321b": (STEM_GUNS, "Make it easier for people to obtain a concealed-carry permit."),
    "CC24_321c": (STEM_GUNS, "Require criminal background checks on all gun sales."),
    "CC24_321d": (STEM_GUNS, "Increase the number of police on the street by 10 percent, even if it means fewer "
                             "funds for other public services."),
    "CC24_321e": (STEM_GUNS, "Decrease the number of police on the street by 10 percent, and increase funding for "
                             "other public services."),
    "CC24_321f": (STEM_GUNS, "Increase spending on mental health and school safety; allow police to confiscate "
                             "guns from people deemed to be dangerous by a judge; prohibit people convicted of "
                             "domestic violence from owning guns; enhance background checks on minors; increase "
                             "penalties for illegal gun purchases."),
    "CC24_323a": (STEM_IMMIG, "Grant legal status to all illegal immigrants who have held jobs and paid taxes for at "
                              "least 3 years, and not been convicted of any felony crimes."),
    "CC24_323b": (STEM_IMMIG, "Increase the number of border patrols on the US-Mexican border."),
    "CC24_323c": (STEM_IMMIG, "Build a wall between the U.S. and Mexico."),
    "CC24_323d": (STEM_IMMIG, "Provide permanent resident status to children of immigrants who were brought to the "
                              "United States by their parents (also known as Dreamers). Provide these immigrants a "
                              "pathway to citizenship if they meet the citizenship requirements and have committed "
                              "no crimes."),
    "CC24_324a": (STEM_ABORT, "Always allow a woman the right to obtain an abortion as a matter of choice."),
    "CC24_324b": (STEM_ABORT, "Permit abortion only in case of rape, incest or when the woman's life is in danger."),
    "CC24_324c": (STEM_ABORT, "Make abortions illegal in all circumstances."),
    "CC24_324d": (STEM_ABORT, "Expand access to abortion, including making it more affordable, broadening the types "
                              "of providers who can offer care, and protecting access to abortion clinics."),
    "CC24_326a": (STEM_PROP, "Give the Environmental Protection Agency power to regulate carbon dioxide emissions."),
    "CC24_326b": (STEM_PROP, "Require that at least 20 percent of electricity be generated with renewable sources "
                             "such as wind, solar, or hydroelectric power."),
    "CC24_326c": (STEM_PROP, "Strengthen the Environmental Protection Agency enforcement of the Clean Air Act and "
                             "Clean Water Act even if it costs U.S. jobs."),
    "CC24_326d": (STEM_PROP, "Increase fossil fuel production in the U.S."),
    "CC24_326e": (STEM_PROP, "Halt new oil and gas leases on federal lands."),
    "CC24_326f": (STEM_PROP, "Prevent the government from banning gas stoves."),
    "CC24_328a": (STEM_PROP, "Relax local zoning laws in your state to allow for construction of more apartments "
                             "and condos."),
    "CC24_328b": (STEM_PROP, "Expand federal tax incentives to encourage developers to build homes for people who "
                             "make less than half of the average income in your area."),
    "CC24_328c": (STEM_PROP, "Require able-bodied adults under 64 years of age who do not have dependents to have a "
                             "job in order to receive Medicaid."),
    "CC24_328d": (STEM_PROP, "Repeal the Affordable Care Act."),
    "CC24_328e": (STEM_PROP, "Expand Medicaid to cover individuals making less than $25,000 and families making less "
                             "than $40,000 a year."),
    "CC24_323f": (STEM_PROP, "Forgive up to $20,000 of student loan debt for each person."),
    "CC24_340a": (STEM_BILLS, "Prohibit government restrictions on the provision of, and access to, contraceptives."),
    "CC24_340b": (STEM_BILLS, "Prohibit government restrictions on the provision of, and access to, abortion "
                              "services."),
    "CC24_340c": (STEM_BILLS, "Require that all federal agencies recognize same-sex marriages and interracial "
                              "marriages."),
    "CC24_340d": (STEM_BILLS, "Ban TikTok unless China sells it to a US company."),
    "CC24_340e": (STEM_BILLS, "Renew the federal surveillance programs that were adopted after 9/11 which allow the "
                              "government to search private electronic data without a search warrant."),
    "CC24_340f": (STEM_BILLS, "Deny access to asylum for immigrants who cross the US-Mexico border illegally."),
    "CC24_341a": (STEM_PROP, "Extend the tax cuts enacted in 2017, which reduced individual and corporate income tax "
                             "rates and limited deductions on mortgage interest and state and local taxes."),
    "CC24_341b": (STEM_PROP, "Raise the corporate income tax rate from 21 percent to 28 percent."),
    "CC24_341c": (STEM_PROP, "Allow tax rates on those earning $400,000 or more a year to rise to 35 percent."),
    "CC24_341d": (STEM_PROP, "Spend $150 billion a year for 8 years on construction and repair of roads and bridges, "
                             "rail, public transit, airports, water systems, broadband internet, and electric grid."),
}
ANSWERS = {1: "Support", 2: "Oppose"}

PARTY = {1: "Democrat", 2: "Republican", 3: "Independent"}
GENDER = {1: "Man", 2: "Woman", 3: "Non-binary", 4: "Other"}
EDUC = {1: "No high school diploma", 2: "High school graduate", 3: "Some college", 4: "2-year college degree",
        5: "4-year college degree", 6: "Post-graduate degree"}
RACE = {1: "White", 2: "Black", 3: "Hispanic", 4: "Asian", 5: "Native American", 6: "Two or more races",
        7: "Other", 8: "Middle Eastern"}
PID7 = {1: "Strong Democrat", 2: "Not very strong Democrat", 3: "Lean Democrat", 4: "Independent",
        5: "Lean Republican", 6: "Not very strong Republican", 7: "Strong Republican", 8: "Not sure"}
IDEO5 = {1: "Very liberal", 2: "Liberal", 3: "Moderate", 4: "Conservative", 5: "Very conservative", 6: "Not sure"}
RELIG = {1: "Protestant", 2: "Roman Catholic", 3: "Mormon", 4: "Eastern or Greek Orthodox", 5: "Jewish",
         6: "Muslim", 7: "Buddhist", 8: "Hindu", 9: "Atheist", 10: "Agnostic", 11: "Nothing in particular",
         12: "Something else"}
RELIGIMP = {1: "Very important", 2: "Somewhat important", 3: "Not too important", 4: "Not at all important"}
INCOME = {1: "Less than $10,000", 2: "$10,000 - $19,999", 3: "$20,000 - $29,999", 4: "$30,000 - $39,999",
          5: "$40,000 - $49,999", 6: "$50,000 - $59,999", 7: "$60,000 - $69,999", 8: "$70,000 - $79,999",
          9: "$80,000 - $99,999", 10: "$100,000 - $119,999", 11: "$120,000 - $149,999", 12: "$150,000 - $199,999",
          13: "$200,000 - $249,999", 14: "$250,000 - $349,999", 15: "$350,000 - $499,999", 16: "$500,000 or more"}
URBAN = {1: "City", 2: "Suburb", 3: "Town", 4: "Rural area", 5: "Other"}
MARSTAT = {1: "Married", 2: "Separated", 3: "Divorced", 4: "Widowed", 5: "Never married",
           6: "Domestic or civil partnership"}
EMPLOY = {1: "Full-time", 2: "Part-time", 3: "Temporarily laid off", 4: "Unemployed", 5: "Retired",
          6: "Permanently disabled", 7: "Homemaker", 8: "Student", 9: "Other"}
STATE = {1: "Alabama", 2: "Alaska", 4: "Arizona", 5: "Arkansas", 6: "California", 8: "Colorado", 9: "Connecticut",
         10: "Delaware", 11: "District of Columbia", 12: "Florida", 13: "Georgia", 15: "Hawaii", 16: "Idaho",
         17: "Illinois", 18: "Indiana", 19: "Iowa", 20: "Kansas", 21: "Kentucky", 22: "Louisiana", 23: "Maine",
         24: "Maryland", 25: "Massachusetts", 26: "Michigan", 27: "Minnesota", 28: "Mississippi", 29: "Missouri",
         30: "Montana", 31: "Nebraska", 32: "Nevada", 33: "New Hampshire", 34: "New Jersey", 35: "New Mexico",
         36: "New York", 37: "North Carolina", 38: "North Dakota", 39: "Ohio", 40: "Oklahoma", 41: "Oregon",
         42: "Pennsylvania", 44: "Rhode Island", 45: "South Carolina", 46: "South Dakota", 47: "Tennessee",
         48: "Texas", 49: "Utah", 50: "Vermont", 51: "Virginia", 53: "Washington", 54: "West Virginia",
         55: "Wisconsin", 56: "Wyoming"}

# persona column (as shown to the model) -> (CES variable, labels)
PERSONA = {
    "gender": ("gender4", GENDER),
    "education": ("educ", EDUC),
    "state": ("inputstate", STATE),
    "type of place": ("urbancity", URBAN),
    "family income": ("faminc_new", INCOME),
    "marital status": ("marstat", MARSTAT),
    "employment": ("employ", EMPLOY),
    "religion": ("religpew", RELIG),
    "importance of religion": ("pew_religimp", RELIGIMP),
    "party identification": ("pid7", PID7),
    "political viewpoint": ("ideo5", IDEO5),
}
PERSONA_ORDER = ["age", "gender", "race or ethnicity", "education", "state", "type of place", "family income",
                 "marital status", "employment", "religion", "importance of religion", "party identification",
                 "political viewpoint"]

N_ITEMS = 18
CONSENSUS = (0.15, 0.85)


def _label(series: pd.Series, labels: dict) -> pd.Series:
    """Codes -> labels; codes without a label (e.g. 'prefer not to say') and missing values -> ''."""
    return pd.to_numeric(series, errors="coerce").map(labels).fillna("")


def prepare(raw_csv: str, out_dir: str) -> dict:
    needed = ["caseid", "birthyr", "race", "hispanic", "pid3"] + [v for v, _ in PERSONA.values()] + list(ITEMS)
    raw = pd.read_csv(raw_csv, usecols=needed, low_memory=False)
    log.info("CES 2024: %d respondents read from %s", len(raw), raw_csv)
    df = raw[raw["pid3"].isin(list(PARTY))].copy()
    white = (df["race"] == 1) & (df["hispanic"] == 2)
    party = df["pid3"].map(PARTY)
    out = pd.DataFrame({"caseid": df["caseid"].astype("int64").astype(str)})
    out["group"] = party + np.where(white, ", white non-Hispanic", ", other race or ethnicity")
    age = SURVEY_YEAR - pd.to_numeric(df["birthyr"], errors="coerce")
    out["age"] = age.map(lambda a: "" if pd.isna(a) else str(int(a)))
    race = _label(df["race"], RACE)
    hisp_note = np.where((df["hispanic"] == 1) & (df["race"] != 3), " (Hispanic)", "")
    out["race or ethnicity"] = race + hisp_note
    for col, (var, labels) in PERSONA.items():
        out[col] = _label(df[var], labels)
    for item in ITEMS:
        out[item] = _label(df[item], ANSWERS)
    out = out[["caseid", "group"] + PERSONA_ORDER + list(ITEMS)]

    # item ranking: support among those who answered, per group and overall
    groups = sorted(out["group"].unique())
    rows = []
    for item, (_stem, text) in ITEMS.items():
        answered = out[item] != ""
        support = out[item] == "Support"
        row = {"item": item, "text": text, "n_answered": int(answered.sum()),
               "support_all": float(support[answered].mean())}
        for g in groups:
            m = answered & (out["group"] == g)
            row[f"support[{g}]"] = float(support[m].mean())
        rates = [row[f"support[{g}]"] for g in groups]
        row["range"] = max(rates) - min(rates)
        row["consensus"] = not (CONSENSUS[0] <= row["support_all"] <= CONSENSUS[1])
        rows.append(row)
    ranking = pd.DataFrame(rows).sort_values(["consensus", "range"], ascending=[True, False]).reset_index(drop=True)
    # non-consensus items come first, by decreasing range; the first N_ITEMS of them are the proposals
    ranking["selected"] = (ranking.index < N_ITEMS) & ~ranking["consensus"]

    os.makedirs(out_dir, exist_ok=True)
    prepared = os.path.join(out_dir, "ces2024_prepared.csv")
    ranked = os.path.join(out_dir, "item_ranking.csv")
    out.to_csv(prepared, index=False)
    ranking.to_csv(ranked, index=False)
    sizes = out["group"].value_counts().to_dict()
    log.info("prepared %d respondents in %d groups: %s", len(out), len(groups), sizes)
    return {"prepared": prepared, "ranking": ranked, "n_respondents": len(out), "group_sizes": sizes,
            "selected_items": ranking.loc[ranking["selected"], "item"].tolist()}


def check_spec(spec_items: list, ranking_csv: str) -> list:
    """Items in the specification that the selection rule would not pick, and vice versa."""
    ranking = pd.read_csv(ranking_csv)
    chosen = set(ranking.loc[ranking["selected"], "item"])
    return sorted(set(spec_items) ^ chosen)
