import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


st.set_page_config(page_title="Diet Plan Predictor", layout="wide", initial_sidebar_state="expanded")

st.markdown(
	"""
	<style>
	.stApp { background: linear-gradient(135deg, #f8f9fa 0%, #e6f7ff 100%); }
	.big-title {font-size:34px; font-weight:600; color:#0f4c81}
	</style>
	""",
	unsafe_allow_html=True,
)

st.markdown("<div class='big-title'>Diet Plan Predictor</div>", unsafe_allow_html=True)
st.write("Interactive app to predict the diet `Label` using Random Forest.")

# --- Sidebar: load file and controls ---
st.sidebar.header("Dataset & Model")
uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"]) 
if uploaded_file is not None:
	df = pd.read_csv(uploaded_file)
else:
	try:
		df = pd.read_csv("Diet Plan Dataset.csv")
	except Exception as e:
		st.sidebar.error("Couldn't load local file. Please upload CSV.")
		st.stop()

if df is None or df.shape[0] == 0:
	st.error("Dataset empty or not found.")
	st.stop()

# Determine target column: prefer 'Label'
target_col = 'Label' if 'Label' in df.columns else df.columns[-1]
st.sidebar.write(f"Target column: **{target_col}**")

# Numeric features for sliders
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if target_col in numeric_cols:
	numeric_cols.remove(target_col)

st.sidebar.markdown("---")
st.sidebar.header("Input sliders (numeric features)")
user_input = {}
if len(numeric_cols) == 0:
	st.sidebar.write("No numeric features found for sliders.")
else:
	for col in numeric_cols:
		series = df[col].dropna()
		min_v = float(series.min())
		max_v = float(series.max())
		med = float(series.median())
		step = (max_v - min_v) / 100 if (max_v - min_v) != 0 else 1.0
		if all(np.equal(np.mod(series, 1), 0)):
			user_input[col] = st.sidebar.slider(col, int(min_v), int(max_v), int(med))
		else:
			user_input[col] = st.sidebar.slider(col, min_v, max_v, med, step=step)

st.sidebar.markdown("---")
test_size = st.sidebar.slider("Test fraction", 0.1, 0.4, 0.25)
n_estimators = st.sidebar.slider("n_estimators", 50, 500, 150, step=10)
random_state = 42

predict_button = st.sidebar.button("Predict")

# --- Preprocess & train model ---
with st.spinner("Preparing data and training model..."):
	df_clean = df.copy()
	X = df_clean.drop(columns=[target_col])
	# One-hot encode categorical features
	X_d = pd.get_dummies(X, drop_first=True)

	y = df_clean[target_col].copy()
	if not pd.api.types.is_numeric_dtype(y):
		le = LabelEncoder()
		y_enc = le.fit_transform(y.astype(str))
		classes = le.classes_
	else:
		le = None
		y_enc = y
		classes = np.unique(y)

	X_train, X_test, y_train, y_test = train_test_split(X_d, y_enc, test_size=test_size, random_state=random_state)
	model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
	model.fit(X_train, y_train)

# --- Main layout ---
col1, col2 = st.columns([2, 1])

with col1:
	with st.expander("Dataset Overview", expanded=True):
		st.subheader("First 5 rows")
		st.dataframe(df.head())

		st.markdown("**Label distribution**")
		label_counts = df[target_col].value_counts().reset_index()
		label_counts.columns = ["label", "count"]
		fig_label = px.bar(label_counts, x='label', y='count', color='label', color_discrete_sequence=px.colors.qualitative.Pastel)
		st.plotly_chart(fig_label, use_container_width=True)

	with st.expander("Numerical Feature Distributions", expanded=False):
		num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
		if target_col in num_cols:
			num_cols.remove(target_col)
		if len(num_cols) == 0:
			st.write("No numeric features to show.")
		else:
			for c in num_cols:
				fig = px.histogram(df, x=c, nbins=30, title=f"Distribution of {c}", color_discrete_sequence=['#636EFA'])
				st.plotly_chart(fig, use_container_width=True)

with col2:
	with st.expander("Model Performance", expanded=True):
		y_pred = model.predict(X_test)
		acc = accuracy_score(y_test, y_pred)
		st.metric("Accuracy", f"{acc:.3f}")
		st.write("**Classification report**")
		st.text(classification_report(y_test, y_pred))
		# Confusion matrix
		cm = confusion_matrix(y_test, y_pred)
		fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale='Blues')
		st.plotly_chart(fig_cm, use_container_width=True)

	with st.expander("Feature Importances", expanded=False):
		importances = model.feature_importances_
		fi = pd.DataFrame({"feature": X_d.columns, "importance": importances})
		fi = fi.sort_values(by='importance', ascending=False).head(20)
		fig_fi = px.bar(fi, x='importance', y='feature', orientation='h', color='importance', color_continuous_scale='Teal')
		st.plotly_chart(fig_fi, use_container_width=True)

# --- Prediction handling ---
if predict_button:
	if len(user_input) == 0:
		st.warning("No numeric sliders available — prediction uses dataset median values for numeric features.")
	# Build input row using medians for missing numeric features
	input_row = {}
	for col in X.columns:
		if col in user_input:
			input_row[col] = user_input[col]
	# For remaining original columns (before get_dummies), fill from medians or mode
	input_df = pd.DataFrame([{}])
	for orig_col in df.drop(columns=[target_col]).columns:
		if orig_col in user_input:
			input_df[orig_col] = [user_input[orig_col]]
		else:
			# fill with median or mode
			series = df[orig_col].dropna()
			if pd.api.types.is_numeric_dtype(series):
				input_df[orig_col] = [series.median()]
			else:
				input_df[orig_col] = [series.mode().iloc[0] if not series.mode().empty else ""]

	input_X = pd.get_dummies(input_df, drop_first=True)
	input_X = input_X.reindex(columns=X_d.columns, fill_value=0)
	pred = model.predict(input_X)[0]
	if le is not None:
		pred_label = le.inverse_transform([pred])[0]
	else:
		pred_label = pred

	st.markdown("---")
	st.markdown("**Prediction Result**")
	st.success(f"Predicted {target_col}: {pred_label}")
	if hasattr(model, 'predict_proba'):
		probs = model.predict_proba(input_X)[0]
		proba_df = pd.DataFrame({ 'class': (le.inverse_transform(range(len(probs))) if le is not None else range(len(probs))), 'prob': probs })
		proba_df = proba_df.sort_values('prob', ascending=False)
		figp = px.bar(proba_df, x='class', y='prob', color='prob', color_continuous_scale='Viridis')
		st.plotly_chart(figp, use_container_width=True)

st.markdown("---")
st.write("Adjust sliders in the sidebar and press **Predict**. Upload a different CSV to test other datasets.")

