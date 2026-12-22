import pandas as pd

def engineer_features(df):
    # create sender and reply-to features
    df["has_sender_email"] = df["sender_email"].notna().astype(int)
    df["has_reply_to"] = df["reply_to"].notna().astype(int)
    df["sender_tld"] = df["sender_email"].str.rsplit(".", n=1).str[-1]
    df["reply_to_tld"] = df["reply_to"].str.rsplit(".", n=1).str[-1]
    df["reply_domain_match"] = "Missing"
    both_domains = df["sender_email"].notna() & df["reply_to"].notna()
    df.loc[both_domains, "reply_domain_match"] = (
        df.loc[both_domains, "sender_email"] ==
        df.loc[both_domains, "reply_to"]
    ).map({True: "Match", False: "Not Match"})

    # fill email features after feature engineering
    df["sender_email"] = df["sender_email"].fillna("Missing")
    df["sender_tld"] = df["sender_tld"].fillna("Missing")
    df["reply_to"] = df["reply_to"].fillna("Missing")
    df["reply_to_tld"] = df["reply_to_tld"].fillna("Missing")
    df["receiver_email"] = df["receiver_email"].fillna("Missing")

    # create is weekend then remove date
    dates = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    df["is_weekend"] = pd.Series(pd.NA, index=df.index, dtype="Int64")
    valid_dates = dates.notna()
    df.loc[valid_dates, "is_weekend"] = (
        dates.loc[valid_dates].dt.dayofweek.isin([5, 6]).astype(int)
    )
    df["is_weekend"] = df["is_weekend"].fillna(0).astype(int)
    df = df.drop(columns=["date"], errors="ignore")

    ## create language presence features
    word_groups = {
        "urgency": ["urgent", "immediately", "asap", "now", "deadline", "today", "soon"],
        "threat": ["suspend", "suspended", "blocked", "expire", "expired", "disabled", "locked", "penalty", "warning"],
        "reward": ["prize", "reward", "refund", "bonus", "gift", "winnings", "claim", "£"],
        "authority": ["security", "administrator", "admin", "official", "department", "compliance", "support"],
        "action": ["click", "verify", "confirm", "update", "reset", "submit", "login", "provide"],
        "politeness": ["please", "kindly", "thank", "thanks", "appreciate", "regards", "sincerely"]
    }
    for column in ["subject", "body"]:
        text = df[column].fillna("").astype(str).str.lower()
        text = text.str.replace(r"<[^>]*>", " ", regex=True)
        # check if subject and body contain sender and receiver name
        df[f"{column}_has_sn"] = text.str.contains(
            r"\[SN\]", regex=True, na=False
        ).astype(int)
        df[f"{column}_has_rn"] = text.str.contains(
            r"\[RN\]", regex=True, na=False
        ).astype(int)
        text = text.str.replace(r"\[(?:SN|RN|EMAIL|PHONE)\]", " ", regex=True)
        # check for word groups in text
        for group, words in word_groups.items():
            pattern = r"\b(?:" + "|".join(words) + r")\b"
            df[f"{column}_has_{group}"] = text.str.contains(pattern, na=False).astype(int)

    # create subject and body text features
    for column in ["subject", "body"]:
        text = df[column].fillna("").astype(str)
        df[f"{column}_length"] = text.str.len()
        df[f"{column}_special_chars_pct"] = text.apply(
            lambda x: sum(not c.isalnum() and not c.isspace() for c in x) / len(x) * 100
            if len(x) > 0 else 0
        )
        df[f"{column}_number_pct"] = text.apply(
            lambda x: sum(c.isdigit() for c in x) / len(x) * 100
            if len(x) > 0 else 0
        )
        if column == "subject":
            df["subject_uppercase_pct"] = text.apply(
                lambda x: sum(c.isupper() for c in x) / sum(c.isalpha() for c in x) * 100
                if sum(c.isalpha() for c in x) > 0 else 0
            )
            df["subject_word_count"] = text.str.split().str.len()

    return df
