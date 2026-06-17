from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.tree import DecisionTreeRegressor
from supabase import create_client

st.set_page_config(page_title="SportTrack Equipment Rental Hub", page_icon="🏸", layout="wide")

# -----------------------------
# SUPABASE CONNECTION
# -----------------------------
@st.cache_resource
def get_supabase_client():
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)


def fetch_table(table_name: str) -> pd.DataFrame:
    """Read one Supabase table and return it as a pandas DataFrame."""
    supabase = get_supabase_client()
    response = supabase.table(table_name).select("*").execute()
    return pd.DataFrame(response.data).fillna("")


def insert_row(table_name: str, row: dict) -> None:
    """Insert one row into a Supabase table."""
    supabase = get_supabase_client()
    supabase.table(table_name).insert(row).execute()


def update_row(table_name: str, key_column: str, key_value: str, updates: dict) -> None:
    """Update rows in a Supabase table by primary key."""
    supabase = get_supabase_client()
    supabase.table(table_name).update(updates).eq(key_column, key_value).execute()


def load_data():
    users = fetch_table("users")
    equipment = fetch_table("equipment")
    rentals = fetch_table("rentals")
    feedback = fetch_table("feedback")
    return users, equipment, rentals, feedback


# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def next_id(prefix: str, series: pd.Series) -> str:
    nums = []
    if series is None or series.empty:
        return f"{prefix}001"
    for value in series.astype(str).tolist():
        if value.startswith(prefix):
            try:
                nums.append(int(value.replace(prefix, "")))
            except ValueError:
                pass
    return f"{prefix}{max(nums + [0]) + 1:03d}"


def condition_score(condition: str) -> float:
    mapping = {"Excellent": 1.0, "Good": 0.85, "Fair": 0.65, "Maintenance": 0.2, "Damaged": 0.1}
    return mapping.get(str(condition), 0.5)


def budget_value(budget: str) -> int:
    mapping = {"Low": 1, "Medium": 2, "High": 3}
    return mapping.get(str(budget), 1)


def status_available(status: str, quantity: int) -> int:
    return int(str(status) == "Available" and int(quantity) > 0)


def is_user_role(role: str) -> bool:
    # Supports both old sample data role names: user and student.
    return str(role).lower() in ["user", "student"]


# -----------------------------
# AI / ML RECOMMENDATION ENGINE
# -----------------------------
def build_training_rows(users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if rentals.empty or users.empty or equipment.empty:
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
                "sport_match": int(user.get("preferred_sport", "") == item.get("sport_type", "") or user.get("preferred_sport", "") == "Any"),
                "budget_match": int(user.get("budget", "") == item.get("price_category", "")),
                "condition_score": condition_score(item.get("condition", "")),
                "available": status_available(item.get("status", ""), int(item.get("quantity", 0))),
                "budget_distance": abs(budget_value(user.get("budget", "")) - budget_value(item.get("price_category", ""))),
                "rating": rating,
            }
        )
    return pd.DataFrame(rows)


def supervised_score_model(users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame):
    training = build_training_rows(users, equipment, rentals)
    feature_cols = ["sport_match", "budget_match", "condition_score", "available", "budget_distance"]

    # Fallback labelled examples for prototype/demo if not enough rental rating data exists yet.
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
    if rentals.empty or users.empty:
        return 0.0

    similar_users = users[
        (users["role"].apply(is_user_role))
        & (users["user_id"] != user["user_id"])
        & (
            (users["preferred_sport"] == user.get("preferred_sport", ""))
            | (users["skill_level"] == user.get("skill_level", ""))
            | (users["budget"] == user.get("budget", ""))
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


def recommendation_reason(user: pd.Series, item: pd.Series, collab: float) -> str:
    reasons = []
    if user.get("preferred_sport", "") == item.get("sport_type", ""):
        reasons.append("matches your preferred sport")
    if user.get("budget", "") == item.get("price_category", ""):
        reasons.append("fits your budget")
    if item.get("condition", "") in ["Excellent", "Good"]:
        reasons.append("good condition")
    if collab > 0:
        reasons.append("popular with similar users")
    return ", ".join(reasons) if reasons else "general recommendation"


def recommend_equipment(user: pd.Series, users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame) -> pd.DataFrame:
    if equipment.empty:
        return pd.DataFrame()

    model, feature_cols = supervised_score_model(users, equipment, rentals)
    scored_rows = []

    for _, item in equipment.iterrows():
        features = {
            "sport_match": int(user.get("preferred_sport", "") == item.get("sport_type", "") or user.get("preferred_sport", "") == "Any"),
            "budget_match": int(user.get("budget", "") == item.get("price_category", "")),
            "condition_score": condition_score(item.get("condition", "")),
            "available": status_available(item.get("status", ""), int(item.get("quantity", 0))),
            "budget_distance": abs(budget_value(user.get("budget", "")) - budget_value(item.get("price_category", ""))),
        }
        predicted_rating = float(model.predict(pd.DataFrame([features])[feature_cols])[0])
        collab = collaborative_boost(user, item["equipment_id"], users, rentals)
        final_score = ((predicted_rating / 5) * 0.75) + (collab * 0.25)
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


# -----------------------------
# RENTAL OPERATIONS
# -----------------------------
def reserve_equipment(user_id: str, equipment_id: str):
    users, equipment, rentals, feedback = load_data()
    item = equipment[equipment["equipment_id"] == equipment_id]
    if item.empty:
        st.error("Equipment not found.")
        return

    item = item.iloc[0]
    quantity = int(item["quantity"])
    status = item["status"]
    if status != "Available" or quantity <= 0:
        st.error("This equipment is not available.")
        return

    rental_id = next_id("R", rentals["rental_id"] if not rentals.empty else pd.Series(dtype=str))
    new_row = {
        "rental_id": rental_id,
        "user_id": user_id,
        "equipment_id": equipment_id,
        "request_date": str(date.today()),
        "borrow_date": None,
        "due_date": None,
        "return_date": None,
        "status": "Pending Approval",
        "condition_before": item["condition"],
        "condition_after": None,
        "rating": None,
    }
    insert_row("rentals", new_row)
    st.success("Reservation submitted. Waiting for admin approval.")
    st.rerun()


def approve_request(rental_id: str):
    users, equipment, rentals, feedback = load_data()
    rental = rentals[rentals["rental_id"] == rental_id]
    if rental.empty:
        st.error("Rental request not found.")
        return

    rental = rental.iloc[0]
    equipment_id = rental["equipment_id"]
    item = equipment[equipment["equipment_id"] == equipment_id]
    if item.empty:
        st.error("Equipment not found.")
        return

    item = item.iloc[0]
    quantity = int(item["quantity"])
    if quantity <= 0 or item["status"] != "Available":
        st.error("Cannot approve. Equipment is unavailable.")
        return

    new_quantity = quantity - 1
    new_status = "Unavailable" if new_quantity == 0 else "Available"
    update_row("equipment", "equipment_id", equipment_id, {"quantity": new_quantity, "status": new_status})
    update_row(
        "rentals",
        "rental_id",
        rental_id,
        {
            "status": "Approved",
            "borrow_date": str(date.today()),
            "due_date": str(date.today() + timedelta(days=3)),
        },
    )
    st.success("Rental request approved.")
    st.rerun()


def update_rental_status(rental_id: str, status: str):
    update_row("rentals", "rental_id", rental_id, {"status": status})
    st.success(f"Rental marked as {status}.")
    st.rerun()


def mark_collected(rental_id: str):
    update_rental_status(rental_id, "Borrowed")


def mark_returned(rental_id: str, condition_after: str):
    users, equipment, rentals, feedback = load_data()
    rental = rentals[rentals["rental_id"] == rental_id]
    if rental.empty:
        st.error("Rental record not found.")
        return

    rental = rental.iloc[0]
    equipment_id = rental["equipment_id"]
    item = equipment[equipment["equipment_id"] == equipment_id]
    if item.empty:
        st.error("Equipment not found.")
        return

    item = item.iloc[0]
    new_quantity = int(item["quantity"]) + 1
    new_status = "Maintenance" if condition_after in ["Damaged", "Maintenance"] else "Available"

    update_row(
        "equipment",
        "equipment_id",
        equipment_id,
        {"quantity": new_quantity, "status": new_status, "condition": condition_after},
    )
    update_row(
        "rentals",
        "rental_id",
        rental_id,
        {"status": "Returned", "return_date": str(date.today()), "condition_after": condition_after},
    )
    st.success("Equipment returned and condition updated.")
    st.rerun()


# -----------------------------
# UI PAGES
# -----------------------------
def login_box(users: pd.DataFrame):
    st.sidebar.title("🏸 SportTrack")
    st.sidebar.caption("SportTrack Equipment Rental Hub")
    email = st.sidebar.text_input("Email")
    password = st.sidebar.text_input("Password", type="password")
    if st.sidebar.button("Login"):
        match = users[(users["email"] == email) & (users["password"] == password)] if not users.empty else pd.DataFrame()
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
        if not users.empty and email in users["email"].tolist():
            st.error("Email already registered.")
            return

        user_id = next_id("U", users["user_id"] if not users.empty else pd.Series(dtype=str))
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
        insert_row("users", new_user)
        st.success("Account created. You can now log in from the sidebar.")
        st.rerun()


def student_dashboard(user: pd.Series, users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame):
    st.title(f"Welcome, {user['name']} 👋")
    col1, col2, col3 = st.columns(3)
    available_count = int(((equipment["status"] == "Available") & (pd.to_numeric(equipment["quantity"]) > 0)).sum()) if not equipment.empty else 0
    col1.metric("Available Equipment", available_count)

    my_active = rentals[(rentals["user_id"] == user["user_id"]) & (rentals["status"].isin(["Pending Approval", "Approved", "Borrowed", "Overdue"]))] if not rentals.empty else pd.DataFrame()
    col2.metric("My Active Rentals", len(my_active))
    col3.metric("My Preferred Sport", user.get("preferred_sport", ""))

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
    if equipment.empty:
        st.info("No equipment data found.")
        return

    search = st.text_input("Search equipment")
    sport_filter = st.selectbox("Filter by sport", ["All"] + sorted(equipment["sport_type"].dropna().unique().tolist()))
    filtered = equipment.copy()
    if search:
        filtered = filtered[filtered["name"].str.contains(search, case=False, na=False) | filtered["sport_type"].str.contains(search, case=False, na=False)]
    if sport_filter != "All":
        filtered = filtered[filtered["sport_type"] == sport_filter]

    for _, item in filtered.iterrows():
        with st.container(border=True):
            c1, c2 = st.columns([3, 1])
            c1.markdown(f"### {item['name']}")
            c1.write(f"{item.get('description', '')}")
            c1.write(f"Sport: {item['sport_type']} | Size: {item.get('size', '')} | Condition: {item['condition']} | Quantity: {item['quantity']}")
            c2.write(f"Status: **{item['status']}**")
            if c2.button("Reserve", key=f"reserve_list_{item['equipment_id']}"):
                reserve_equipment(user["user_id"], item["equipment_id"])


def my_rentals_page(user: pd.Series, equipment: pd.DataFrame, rentals: pd.DataFrame, feedback: pd.DataFrame):
    st.title("My Rentals")
    if rentals.empty:
        st.info("You do not have any rental records yet.")
        return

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
            rental_row = rentals[rentals["rental_id"] == selected].iloc[0]
            update_row("rentals", "rental_id", selected, {"rating": int(rating)})

            feedback_id = next_id("F", feedback["feedback_id"] if not feedback.empty else pd.Series(dtype=str))
            new_feedback = {
                "feedback_id": feedback_id,
                "user_id": user["user_id"],
                "equipment_id": rental_row["equipment_id"],
                "rating": int(rating),
                "comment": comment,
                "feedback_date": str(date.today()),
            }
            insert_row("feedback", new_feedback)
            st.success("Feedback submitted. Thank you!")
            st.rerun()


def admin_dashboard(users: pd.DataFrame, equipment: pd.DataFrame, rentals: pd.DataFrame):
    st.title("Admin Dashboard")
    pending = rentals[rentals["status"] == "Pending Approval"] if not rentals.empty else pd.DataFrame()
    borrowed = rentals[rentals["status"] == "Borrowed"] if not rentals.empty else pd.DataFrame()

    today = date.today()
    overdue_count = 0
    for _, row in borrowed.iterrows():
        if row.get("due_date") and pd.to_datetime(row["due_date"]).date() < today:
            overdue_count += 1

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Equipment", len(equipment))
    available_count = int(((equipment["status"] == "Available") & (pd.to_numeric(equipment["quantity"]) > 0)).sum()) if not equipment.empty else 0
    col2.metric("Available", available_count)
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
    active = rentals[rentals["status"].isin(["Approved", "Borrowed"])] if not rentals.empty else pd.DataFrame()
    if active.empty:
        st.info("No approved or borrowed items currently.")
    else:
        merged = active.merge(users[["user_id", "name"]], on="user_id", how="left").merge(equipment[["equipment_id", "name"]], on="equipment_id", how="left", suffixes=("_user", "_equipment"))
        for _, row in merged.iterrows():
            with st.container(border=True):
                st.write(f"**{row['rental_id']}** | {row['name_user']} | {row['name_equipment']} | Status: **{row['status']}**")
                c1, c2 = st.columns(2)
                if row["status"] == "Approved" and c1.button("Mark as Collected", key=f"collect_{row['rental_id']}"):
                    mark_collected(row["rental_id"])
                condition_after = c2.selectbox("Condition after return", ["Good", "Fair", "Damaged", "Maintenance"], key=f"condition_{row['rental_id']}")
                if c2.button("Mark as Returned", key=f"return_{row['rental_id']}"):
                    mark_returned(row["rental_id"], condition_after)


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
        if not name or not category:
            st.error("Please enter equipment name and category.")
            return
        equipment_id = next_id("E", equipment["equipment_id"] if not equipment.empty else pd.Series(dtype=str))
        new_item = {
            "equipment_id": equipment_id,
            "name": name,
            "sport_type": sport_type,
            "category": category,
            "size": size,
            "condition": condition,
            "price_category": price_category,
            "status": "Available" if condition not in ["Maintenance", "Damaged"] else "Maintenance",
            "quantity": int(quantity),
            "description": description,
        }
        insert_row("equipment", new_item)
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


# -----------------------------
# MAIN APP ROUTER
# -----------------------------
def main():
    try:
        users, equipment, rentals, feedback = load_data()
    except Exception as e:
        st.error("Could not connect to Supabase. Please check your .streamlit/secrets.toml and Supabase table permissions/RLS.")
        st.exception(e)
        return

    if "user_id" not in st.session_state:
        page = st.sidebar.radio("Menu", ["Login", "Register"])
        login_box(users)
        if page == "Register":
            registration_page(users)
        else:
            st.title("🏸 Sports Equipment Rental Hub")
            st.subheader("AI-Based Storage Tracking System")
            st.write("Login from the sidebar to start borrowing, tracking, and managing sports equipment.")
            st.info("This Supabase version stores users, equipment, rentals, and feedback in a real PostgreSQL database.")
        return

    user_match = users[users["user_id"] == st.session_state["user_id"]]
    if user_match.empty:
        st.session_state.clear()
        st.error("User not found. Please log in again.")
        st.rerun()

    user = user_match.iloc[0]
    st.sidebar.success(f"Logged in as {user['name']} ({user['role']})")
    if st.sidebar.button("Logout"):
        st.session_state.clear()
        st.rerun()

    if str(user["role"]).lower() == "admin":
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
