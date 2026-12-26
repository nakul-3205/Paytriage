import numpy as np
import pandas as pd
import config as c

def make_users(rng):
    start = pd.Timestamp(c.START_DATE)
    age_days = rng.integers(1, 900, c.N_USERS)
    return pd.DataFrame({
        "user_id": [f"U{i:05d}" for i in range(c.N_USERS)],
        "signup_date": start - pd.to_timedelta(age_days, unit="D"),
        "city": rng.choice(c.CITIES, c.N_USERS),
        "home_device_id": [f"D{i:05d}" for i in range(c.N_USERS)],
        "kyc_level": rng.choice(["min", "full"], c.N_USERS, p=[0.2, 0.8]),
    })
def make_merchants(rng):
    n = c.N_MERCHANTS
    start = pd.Timestamp(c.START_DATE)

    # 10% naye merchants, baaki pehle se active
    is_new = rng.random(n) < 0.10
    days_before = rng.integers(1, 901, n)
    days_since_start = rng.integers(0, c.DAYS, n)

    onboarded_date = np.where(
        is_new,
        (start + pd.to_timedelta(days_since_start, unit="D")).to_numpy(),
        (start - pd.to_timedelta(days_before, unit="D")).to_numpy(),
    )

    return pd.DataFrame({
        "merchant_id": [f"M{i:04d}" for i in range(n)],
        "category": rng.choice(c.CATEGORIES, n),
        "city": rng.choice(c.CITIES, n),
        "onboarded_date": pd.to_datetime(onboarded_date),
    })


def make_transactions(rng, users, merchants):
    n = c.N_ATTEMPTS
    start = pd.Timestamp(c.START_DATE)
    user_count = len(users)
    merchant_count = len(merchants)

    # Har user ka apna amount aur active-time pattern
    usual_amount = rng.lognormal(mean=np.log(400), sigma=0.8, size=user_count)
    usual_hour = rng.integers(7, 23, size=user_count)
    favourite_merchants = rng.integers(0, merchant_count, size=(user_count, 8))

    user_idx = rng.integers(0, user_count, size=n)
    favourite_idx = rng.integers(0, 8, size=n)
    merchant_idx = favourite_merchants[user_idx, favourite_idx]

    hour = np.rint(
        rng.normal(usual_hour[user_idx], 2.5)
    ).astype(int) % 24

    day = rng.integers(0, c.DAYS, size=n)
    second = rng.integers(0, 3600, size=n)
    ts = start + pd.to_timedelta(
        day * 86400 + hour * 3600 + second,
        unit="s",
    )

    # Merchant onboard hone se pehle usko payment assign nahi hogi
    onboard_dates = merchants["onboarded_date"].to_numpy()
    old_merchants = np.flatnonzero(onboard_dates < start.to_datetime64())

    if len(old_merchants) == 0:
        raise ValueError("At least one merchant must be onboarded before START_DATE")

    too_early = ts.to_numpy() < onboard_dates[merchant_idx]
    merchant_idx[too_early] = rng.choice(
        old_merchants,
        size=too_early.sum(),
    )

    transactions = pd.DataFrame({
        "ts": ts,
        "user_id": users["user_id"].to_numpy()[user_idx],
        "merchant_id": merchants["merchant_id"].to_numpy()[merchant_idx],
        "amount": (
            usual_amount[user_idx] * rng.lognormal(0, 0.6, size=n)
        ).clip(1, None).round(2),
        "device_id": users["home_device_id"].to_numpy()[user_idx],
        "status": "success",
    })

    transactions = transactions.sort_values("ts", ignore_index=True)
    transactions.insert(0, "txn_id", [f"T{i:07d}" for i in range(n)])
    transactions.insert(1, "order_id", [f"O{i:07d}" for i in range(n)])
    transactions.insert(2, "attempt_no", 1)

    return transactions
if __name__ == "__main__":
    rng = np.random.default_rng(c.SEED)

    users = make_users(rng)
    merchants = make_merchants(rng)
    transactions = make_transactions(rng, users, merchants)

    users.to_csv("data/raw/users.csv", index=False)
    merchants.to_csv("data/raw/merchants.csv", index=False)
    transactions.to_csv("data/raw/transactions.csv", index=False)

    print(f"Users: {len(users):,}")
    print(f"Merchants: {len(merchants):,}")
    print(f"Payment attempts: {len(transactions):,}")
    print(transactions[["amount"]].describe())