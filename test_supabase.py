import streamlit as st
from supabase import create_client
import pandas as pd

st.title("Supabase Connection Test")

url = st.secrets["SUPABASE_URL"]
key = st.secrets["SUPABASE_KEY"]

supabase = create_client(url, key)

response = supabase.table("equipment").select("*").execute()

df = pd.DataFrame(response.data)

st.subheader("Equipment Table from Supabase")
st.dataframe(df)