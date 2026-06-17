import os
from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeRegressor

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
USERS_PATH = os.path.join(DATA_DIR, "users.csv")
EQUIPMENT_PATH = os.path.join(DATA_DIR, "equipment.csv")
RENTALS_PATH = os.path.join(DATA_DIR, "rentals.csv")
FEEDBACK_PATH = os.path.join(DATA_DIR, "feedback.csv")

st.set_page_config(page_title="SportTrack", page_icon="🏀", layout="wide")


def load_csv(path: str) -> pd.DataFrame:
    if os.path.exists(path):
        return pd.read_csv(path).fillna("")
    return pd.DataFrame()


def save_csv(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)


def load_data():
    return (
        load_csv(USERS_PATH),
        load_csv(EQUIPMENT_PATH),
        load_csv(RENTALS_PATH),
        load_csv(FEEDBACK_PATH),
    )


def next_id(prefix: str, series: pd.Series) -> str:
    nums = []
    for value in series.astype(str).tolist():
        if value.startswith(prefix):
            try:
                nums.append(int(value.replace(prefix, "")))
            except ValueError:
                pass
    return f"{prefix}{max(nums + [0]) + 1:03d}"


def condition_score(condition: str) -> float:
    mapping = {"Excellent": 1.0, "Good": 0.85, "Fair": 0.65, "Maintenance": 0.2, "Damaged": 0.1}
    return mapping.get(condition, 0.5)


def budget_value(budget: str) -> int:
    mapping = {"Low": 1, "Medium": 2, "High": 3}
    return mapping.get(budget, 1)


def status_available(status: str, quantity: int) -> int:
    return int(status == "Available" and quantity > 0)


def build_training_rows(users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if rentals.empty:
        return pd.DataFrame()

    for _, rental in rentals.iterrows():
        user = users[users["user_id"] == rental["user_id"]]
        item = equipment[equipment["equipment_id"] == rental["equipment_id"]]
        if user.empty or item.empty:
            continue
        user = user.iloc[0]
        item = item.iloc[0]
        rating = rental.get("rating", "")
        try:
            rating = float(rating)
        except Exception:
            rating = 3.0

        rows.append(
            {
                "sport_match": int(user["preferred_sport"] == item["sport_type"] or user["preferred_sport"] == "Any"),
                "budget_match": int(user["budget"] == item["price_category"]),
                "condition_score": condition_score(item["condition"]),
                "available": status_available(item["status"], int(item["quantity"])),
                "budget_distance": abs(budget_value(user["budget"]) - budget_value(item["price_category"])),
                "rating": rating,
            }
        )
    return pd.DataFrame(rows)


def supervised_score_model(users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame):
    training = build_training_rows(users, equipment, rentals)
    feature_cols = ["sport_match", "budget_match", "condition_score", "available", "budget_distance"]

    # If there are too few labelled records, create simple fallback examples for demo purpose.
    if len(training) < 5:
        training = pd.DataFrame(
            [
                [1, 1, 1.0, 1, 0, 5.0],
                [1, 1, 0.85, 1, 0, 4.5],
                [1, 0, 0.85, 1, 1, 4.0],
                [0, 1, 0.85, 1, 0, 3.2],
                [0, 0, 0.65, 1, 1, 2.8],
                [1, 1, 0.2, 0, 0, 1.5],
                [0, 0, 0.1, 0, 2, 1.0],
            ],
            columns=feature_cols + ["rating"],
        )

    model = DecisionTreeRegressor(max_depth=4, random_state=42)
    model.fit(training[feature_cols], training["rating"])
    return model, feature_cols


def collaborative_boost(user: pd.Series, item_id: str, users: pd.DataFrame, rentals: pd.DataFrame) -> float:
    if rentals.empty:
        return 0.0
    similar_users = users[
        (users["role"] == "user")
        & (users["user_id"] != user["user_id"])
        & (
            (users["preferred_sport"] == user["preferred_sport"])
            | (users["skill_level"] == user["skill_level"])
            | (users["budget"] == user["budget"])
        )
    ]
    if similar_users.empty:
        return 0.0
    similar_ids = similar_users["user_id"].tolist()
    similar_rentals = rentals[(rentals["user_id"].isin(similar_ids)) & (rentals["equipment_id"] == item_id)]
    if similar_rentals.empty:
        return 0.0
    ratings = pd.to_numeric(similar_rentals.get("rating", pd.Series(dtype=float)), errors="coerce").dropna()
    if ratings.empty:
        return 0.2
    return min(float(ratings.mean()) / 5, 1.0)


def recommend_equipment(user: pd.Series, users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame) -> pd.DataFrame:
    model, feature_cols = supervised_score_model(users, equipment, rentals)
    scored_rows = []

    for _, item in equipment.iterrows():
        features = {
            "sport_match": int(user["preferred_sport"] == item["sport_type"] or user["preferred_sport"] == "Any"),
            "budget_match": int(user["budget"] == item["price_category"]),
            "condition_score": condition_score(item["condition"]),
            "available": status_available(item["status"], int(item["quantity"])),
            "budget_distance": abs(budget_value(user["budget"]) - budget_value(item["price_category"])),
        }
        predicted_rating = float(model.predict(pd.DataFrame([features])[feature_cols])[0])
        collab = collaborative_boost(user, item["equipment_id"], users, rentals)
        final_score = (predicted_rating / 5 * 0.75) + (collab * 0.25)
        final_score = final_score * 100

        scored_rows.append(
            {
                "equipment_id": item["equipment_id"],
                "name": item["name"],
                "sport_type": item["sport_type"],
                "condition": item["condition"],
                "price_category": item["price_category"],
                "status": item["status"],
                "quantity": item["quantity"],
                "recommendation_score": round(final_score, 1),
                "reason": recommendation_reason(user, item, collab),
            }
        )

    recs = pd.DataFrame(scored_rows)
    recs = recs[(recs["status"] == "Available") & (pd.to_numeric(recs["quantity"]) > 0)]
    return recs.sort_values("recommendation_score", ascending=False).reset_index(drop=True)


def recommendation_reason(user: pd.Series, item: pd.Series, collab: float) -> str:
    reasons = []
    if user["preferred_sport"] == item["sport_type"]:
        reasons.append("matches your preferred sport")
    if user["budget"] == item["price_category"]:
        reasons.append("fits your budget")
    if item["condition"] in ["Excellent", "Good"]:
        reasons.append("good condition")
    if collab > 0:
        reasons.append("popular with similar users")
    return ", ".join(reasons) if reasons else "general recommendation"


def reserve_equipment(user_id: str, equipment_id: str):
    users, equipment, rentals, feedback = load_data()
    item_idx = equipment.index[equipment["equipment_id"] == equipment_id]
    if len(item_idx) == 0:
        st.error("Equipment not found.")
        return
    idx = item_idx[0]
    quantity = int(equipment.at[idx, "quantity"])
    status = equipment.at[idx, "status"]
    if status != "Available" or quantity <= 0:
        st.error("This equipment is not available.")
        return

    rental_id = next_id("R", rentals["rental_id"] if not rentals.empty else pd.Series(dtype=str))
    new_row = {
        "rental_id": rental_id,
        "user_id": user_id,
        "equipment_id": equipment_id,
        "request_date": str(date.today()),
        "borrow_date": "",
        "due_date": "",
        "return_date": "",
        "status": "Pending Approval",
        "condition_before": equipment.at[idx, "condition"],
        "condition_after": "",
        "rating": "",
    }
    rentals = pd.concat([rentals, pd.DataFrame([new_row])], ignore_index=True)
    save_csv(rentals, RENTALS_PATH)
    st.success("Reservation submitted. Waiting for admin approval.")


def login_box(users: pd.DataFrame):
    st.sidebar.title("🏀 SportTrack")
    st.sidebar.caption("Sports Equipment Rental Hub")
    email = st.sidebar.text_input("Email")
    password = st.sidebar.text_input("Password", type="password")
    if st.sidebar.button("Login"):
        match = users[(users["email"] == email) & (users["password"] == password)]
        if match.empty:
            st.sidebar.error("Invalid email or password")
        else:
            st.session_state["user_id"] = match.iloc[0]["user_id"]
            st.session_state["role"] = match.iloc[0]["role"]
            st.rerun()

    with st.sidebar.expander("Demo Accounts"):
        st.write("User: afiq@student.edu / 123")
        st.write("Admin: admin@sportease.edu / admin123")


def registration_page(users: pd.DataFrame):
    st.header("Create New User Account")
    with st.form("register_form"):
        name = st.text_input("Name")
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        preferred_sport = st.selectbox("Preferred Sport", ["Badminton", "Football", "Basketball", "Volleyball", "Fitness", "Table Tennis", "Futsal", "Netball", "Any"])
        skill_level = st.selectbox("Skill Level", ["Beginner", "Intermediate", "Advanced"])
        budget = st.selectbox("Budget", ["Low", "Medium", "High"])
        submitted = st.form_submit_button("Register")
    if submitted:
        if not name or not email or not password:
            st.error("Please complete all required fields.")
            return
        if email in users["email"].tolist():
            st.error("Email already registered.")
            return
        user_id = next_id("U", users["user_id"])
        new_user = {
            "user_id": user_id,
            "name": name,
            "email": email,
            "password": password,
            "role": "user",
            "preferred_sport": preferred_sport,
            "skill_level": skill_level,
            "budget": budget,
        }
        users = pd.concat([users, pd.DataFrame([new_user])], ignore_index=True)
        save_csv(users, USERS_PATH)
        st.success("Account created. You can now log in from the sidebar.")


def student_dashboard(user: pd.Series, users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame):
    st.title(f"Welcome, {user['name']} 👋")
    col1, col2, col3 = st.columns(3)
    col1.metric("Available Equipment", int(((equipment["status"] == "Available") & (pd.to_numeric(equipment["quantity"]) > 0)).sum()))
    my_active = rentals[(rentals["user_id"] == user["user_id"]) & (rentals["status"].isin(["Pending Approval", "Approved", "Borrowed", "Overdue"]))]
    col2.metric("My Active Rentals", len(my_active))
    col3.metric("My Preferred Sport", user["preferred_sport"])

    st.subheader("AI Recommended Equipment")
    recs = recommend_equipment(user, users, equipment, rentals).head(5)
    if recs.empty:
        st.info("No available recommendation yet.")
    else:
        for _, row in recs.iterrows():
            with st.container(border=True):
                c1, c2 = st.columns([3, 1])
                c1.markdown(f"### {row['name']}")
                c1.write(f"Sport: {row['sport_type']} | Condition: {row['condition']} | Budget: {row['price_category']}")
                c1.caption(f"Reason: {row['reason']}")
                c2.metric("Match", f"{row['recommendation_score']}%")
                if c2.button("Reserve", key=f"reserve_dash_{row['equipment_id']}"):
                    reserve_equipment(user["user_id"], row["equipment_id"])


def equipment_page(user: pd.Series, equipment: pd.DataFrame):
    st.title("Equipment List")
    search = st.text_input("Search equipment")
    sport_filter = st.selectbox("Filter by sport", ["All"] + sorted(equipment["sport_type"].unique().tolist()))
    filtered = equipment.copy()
    if search:
        filtered = filtered[filtered["name"].str.contains(search, case=False) | filtered["sport_type"].str.contains(search, case=False)]
    if sport_filter != "All":
        filtered = filtered[filtered["sport_type"] == sport_filter]

    for _, item in filtered.iterrows():
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"### {item['name']}")
            c1.write(f"{item['description']}")
            c1.write(f"Sport: {item['sport_type']} | Size: {item['size']} | Condition: {item['condition']} | Quantity: {item['quantity']}")
            c2.write(f"Status: **{item['status']}**")
            if c2.button("Reserve", key=f"reserve_list_{item['equipment_id']}"):
                reserve_equipment(user["user_id"], item["equipment_id"])


def my_rentals_page(user: pd.Series, equipment: pd.DataFrame, rentals: pd.DataFrame, feedback: pd.DataFrame):
    st.title("My Rentals")
    my = rentals[rentals["user_id"] == user["user_id"]].merge(equipment[["equipment_id", "name", "sport_type"]], on="equipment_id", how="left")
    if my.empty:
        st.info("You do not have any rental records yet.")
        return
    st.dataframe(my[["rental_id", "name", "sport_type", "request_date", "borrow_date", "due_date", "return_date", "status", "rating"]], use_container_width=True)

    returned_without_rating = my[(my["status"] == "Returned") & ((my["rating"] == "") | (my["rating"].isna()))]
    if not returned_without_rating.empty:
        st.subheader("Give Feedback")
        selected = st.selectbox("Select returned equipment", returned_without_rating["rental_id"].tolist())
        rating = st.slider("Rating", 1, 5, 5)
        comment = st.text_area("Comment")
        if st.button("Submit Feedback"):
            rental_idx = rentals.index[rentals["rental_id"] == selected][0]
            rentals.at[rental_idx, "rating"] = rating
            save_csv(rentals, RENTALS_PATH)
            rental_row = rentals.loc[rental_idx]
            feedback_id = next_id("F", feedback["feedback_id"] if not feedback.empty else pd.Series(dtype=str))
            new_feedback = {
                "feedback_id": feedback_id,
                "user_id": user["user_id"],
                "equipment_id": rental_row["equipment_id"],
                "rating": rating,
                "comment": comment,
            }
            feedback = pd.concat([feedback, pd.DataFrame([new_feedback])], ignore_index=True)
            save_csv(feedback, FEEDBACK_PATH)
            st.success("Feedback submitted. Thank you!")
            st.rerun()


def admin_dashboard(users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame):
    st.title("Admin Dashboard")
    pending = rentals[rentals["status"] == "Pending Approval"]
    borrowed = rentals[rentals["status"] == "Borrowed"]
    today = date.today()
    overdue_count = 0
    for _, row in borrowed.iterrows():
        if row["due_date"] and pd.to_datetime(row["due_date"]).date() < today:
            overdue_count += 1

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Equipment", len(equipment))
    col2.metric("Available", int(((equipment["status"] == "Available") & (pd.to_numeric(equipment["quantity"]) > 0)).sum()))
    col3.metric("Pending Requests", len(pending))
    col4.metric("Overdue", overdue_count)

    st.subheader("Rental Requests")
    if pending.empty:
        st.info("No pending rental requests.")
    else:
        merged = pending.merge(users[["user_id", "name"]], on="user_id", how="left").merge(equipment[["equipment_id", "name", "quantity"]], on="equipment_id", how="left", suffixes=("_user", "_equipment"))
        for _, row in merged.iterrows():
            with st.container(border=True):
                st.write(f"**Request:** {row['rental_id']} | **User:** {row['name_user']} | **Equipment:** {row['name_equipment']}")
                c1, c2 = st.columns(2)
                if c1.button("Approve", key=f"approve_{row['rental_id']}"):
                    approve_request(row["rental_id"])
                if c2.button("Reject", key=f"reject_{row['rental_id']}"):
                    update_rental_status(row["rental_id"], "Rejected")

    st.subheader("Borrowed / Return Management")
    borrowed = rentals[rentals["status"].isin(["Approved", "Borrowed"])]
    if borrowed.empty:
        st.info("No approved or borrowed items currently.")
    else:
        merged = borrowed.merge(users[["user_id", "name"]], on="user_id", how="left").merge(equipment[["equipment_id", "name"]], on="equipment_id", how="left", suffixes=("_user", "_equipment"))
        for _, row in merged.iterrows():
            with st.container(border=True):
                st.write(f"**{row['rental_id']}** | {row['name_user']} | {row['name_equipment']} | Status: **{row['status']}**")
                c1, c2 = st.columns(2)
                if row["status"] == "Approved" and c1.button("Mark as Collected", key=f"collect_{row['rental_id']}"):
                    mark_collected(row["rental_id"])
                condition_after = c2.selectbox("Condition after return", ["Good", "Fair", "Damaged", "Maintenance"], key=f"condition_{row['rental_id']}")
                if c2.button("Mark as Returned", key=f"return_{row['rental_id']}"):
                    mark_returned(row["rental_id"], condition_after)


def approve_request(rental_id: str):
    users, equipment, rentals, feedback = load_data()
    rental_idx = rentals.index[rentals["rental_id"] == rental_id][0]
    equipment_id = rentals.at[rental_idx, "equipment_id"]
    item_idx = equipment.index[equipment["equipment_id"] == equipment_id][0]
    quantity = int(equipment.at[item_idx, "quantity"])
    if quantity <= 0 or equipment.at[item_idx, "status"] != "Available":
        st.error("Cannot approve. Equipment is unavailable.")
        return
    equipment.at[item_idx, "quantity"] = quantity - 1
    if int(equipment.at[item_idx, "quantity"]) == 0:
        equipment.at[item_idx, "status"] = "Unavailable"
    rentals.at[rental_idx, "status"] = "Approved"
    rentals.at[rental_idx, "borrow_date"] = str(date.today())
    rentals.at[rental_idx, "due_date"] = str(date.today() + timedelta(days=3))
    save_csv(equipment, EQUIPMENT_PATH)
    save_csv(rentals, RENTALS_PATH)
    st.success("Rental request approved.")
    st.rerun()


def update_rental_status(rental_id: str, status: str):
    users, equipment, rentals, feedback = load_data()
    rental_idx = rentals.index[rentals["rental_id"] == rental_id][0]
    rentals.at[rental_idx, "status"] = status
    save_csv(rentals, RENTALS_PATH)
    st.success(f"Rental marked as {status}.")
    st.rerun()


def mark_collected(rental_id: str):
    update_rental_status(rental_id, "Borrowed")


def mark_returned(rental_id: str, condition_after: str):
    users, equipment, rentals, feedback = load_data()
    rental_idx = rentals.index[rentals["rental_id"] == rental_id][0]
    equipment_id = rentals.at[rental_idx, "equipment_id"]
    item_idx = equipment.index[equipment["equipment_id"] == equipment_id][0]
    equipment.at[item_idx, "quantity"] = int(equipment.at[item_idx, "quantity"]) + 1
    equipment.at[item_idx, "status"] = "Maintenance" if condition_after in ["Damaged", "Maintenance"] else "Available"
    equipment.at[item_idx, "condition"] = condition_after
    rentals.at[rental_idx, "status"] = "Returned"
    rentals.at[rental_idx, "return_date"] = str(date.today())
    rentals.at[rental_idx, "condition_after"] = condition_after
    save_csv(equipment, EQUIPMENT_PATH)
    save_csv(rentals, RENTALS_PATH)
    st.success("Equipment returned and condition updated.")
    st.rerun()


def manage_equipment_page(equipment: pd.DataFrame):
    st.title("Manage Equipment")
    st.dataframe(equipment, use_container_width=True)
    st.subheader("Add New Equipment")
    with st.form("add_equipment"):
        name = st.text_input("Equipment Name")
        sport_type = st.selectbox("Sport Type", ["Badminton", "Football", "Basketball", "Volleyball", "Fitness", "Table Tennis", "Futsal", "Netball"])
        category = st.text_input("Category")
        size = st.text_input("Size", value="Standard")
        condition = st.selectbox("Condition", ["Excellent", "Good", "Fair", "Maintenance", "Damaged"])
        price_category = st.selectbox("Price Category", ["Low", "Medium", "High"])
        quantity = st.number_input("Quantity", min_value=1, value=1)
        description = st.text_area("Description")
        submitted = st.form_submit_button("Add Equipment")
    if submitted:
        equipment_id = next_id("E", equipment["equipment_id"])
        new_item = {
            "equipment_id": equipment_id,
            "name": name,
            "sport_type": sport_type,
            "category": category,
            "size": size,
            "condition": condition,
            "price_category": price_category,
            "status": "Available" if condition not in ["Maintenance", "Damaged"] else "Maintenance",
            "quantity": quantity,
            "description": description,
        }
        equipment = pd.concat([equipment, pd.DataFrame([new_item])], ignore_index=True)
        save_csv(equipment, EQUIPMENT_PATH)
        st.success("Equipment added.")
        st.rerun()


def reports_page(equipment: pd.DataFrame, rentals: pd.DataFrame):
    st.title("Reports")
    if rentals.empty:
        st.info("No rental data available yet.")
        return
    merged = rentals.merge(equipment[["equipment_id", "name", "sport_type"]], on="equipment_id", how="left")
    st.subheader("Most Borrowed Equipment")
    most = merged[merged["status"].isin(["Returned", "Borrowed", "Approved"])].groupby(["equipment_id", "name"]).size().reset_index(name="total_rentals").sort_values("total_rentals", ascending=False)
    st.dataframe(most, use_container_width=True)
    st.subheader("Sport Category Demand")
    demand = merged.groupby("sport_type").size().reset_index(name="total_requests").sort_values("total_requests", ascending=False)
    st.bar_chart(demand.set_index("sport_type"))


def main():
    users, equipment, rentals, feedback = load_data()

    if "user_id" not in st.session_state:
        page = st.sidebar.radio("Menu", ["Login", "Register"])
        login_box(users)
        if page == "Register":
            registration_page(users)
        else:
            st.title("SportTrack")
            st.subheader("Smart Sports Equipment Rental Hub")
            st.write("Login from the sidebar to start borrowing, tracking, and managing sports equipment.")
            st.info("This prototype includes equipment storage tracking, rental approval, returns, and an AI recommendation engine.")
        return

    user = users[users["user_id"] == st.session_state["user_id"]].iloc[0]
    st.sidebar.success(f"Logged in as {user['name']} ({user['role']})")
    if st.sidebar.button("Logout"):
        st.session_state.clear()
        st.rerun()

    if user["role"] == "admin":
        page = st.sidebar.radio("Admin Menu", ["Dashboard", "Manage Equipment", "Reports"])
        if page == "Dashboard":
            admin_dashboard(users, equipment, rentals)
        elif page == "Manage Equipment":
            manage_equipment_page(equipment)
        else:
            reports_page(equipment, rentals)
    else:
        page = st.sidebar.radio("User Menu", ["Dashboard", "Equipment List", "My Rentals"])
        if page == "Dashboard":
            student_dashboard(user, users, equipment, rentals)
        elif page == "Equipment List":
            equipment_page(user, equipment)
        else:
            my_rentals_page(user, equipment, rentals, feedback)


if __name__ == "__main__":
    main()
