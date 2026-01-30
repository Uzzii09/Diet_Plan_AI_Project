import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report


@st.cache(allow_output_mutation=True)
def load_data(path="Diet Plan Dataset.csv"):
	df = pd.read_csv(path)
	return df


@st.cache(allow_output_mutation=True)
def train_model(df, target_col):
	X = df.drop(columns=[target_col])
	y = df[target_col]

	# Keep only numeric features for the sliders and model
	X_num = X.select_dtypes(include=[np.number]).copy()

	# Encode target if necessary
	le = None
	if y.dtype == object or y.dtype.name == 'category':
		le = LabelEncoder()
		y_encoded = le.fit_transform(y.astype(str))
	else:
		y_encoded = y.values

	X_train, X_test, y_train, y_test = train_test_split(
		X_num, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded if len(np.unique(y_encoded))>1 else None
	)

	rf = RandomForestClassifier(n_estimators=200, random_state=42)
	rf.fit(X_train, y_train)

	y_pred = rf.predict(X_test)
	acc = accuracy_score(y_test, y_pred)
	report = classification_report(y_test, y_pred, output_dict=True)

	feat_imp = pd.Series(rf.feature_importances_, index=X_num.columns).sort_values(ascending=False)

	return {
		"model": rf,
		"le": le,
		"acc": acc,
		"report": report,
		"feature_importances": feat_imp,
		"numeric_features": X_num.columns.tolist(),
	}


def main():
	st.set_page_config(page_title="Diet Plan Classifier", layout="wide", page_icon="🍎")

	df = load_data()

	# Determine target column
	target_col = "Label" if "Label" in df.columns else df.columns[-1]

	# Train model (cached)
	with st.spinner("Training model..."):
		model_data = train_model(df, target_col)

	st.markdown("# 🎨 Diet Plan Classifier")
	st.markdown("Use the sidebar to set feature values and predict the diet label.")

	# Sidebar inputs
	st.sidebar.header("Input Features")
	sliders = {}
	numeric_cols = model_data["numeric_features"]
	if not numeric_cols:
		st.sidebar.error("No numeric features found for sliders.")
	for col in numeric_cols:
		col_min = float(df[col].min())
		col_max = float(df[col].max())
		col_mean = float(df[col].median())
		# choose step
		step = 1 if float(col_max).is_integer() and float(col_min).is_integer() else (col_max - col_min) / 100.0
		if step == 0:
			step = 0.01
		if float(col_min).is_integer() and float(col_max).is_integer():
			sliders[col] = st.sidebar.slider(col, int(col_min), int(col_max), int(col_mean))
		else:
			sliders[col] = st.sidebar.slider(col, col_min, col_max, col_mean, step=step)

	predict_btn = st.sidebar.button("Predict")

	# Layout: two columns
	col1, col2 = st.columns([2, 1])

	with col1:
		with st.expander("Dataset Overview", expanded=True):
			st.subheader("First 5 rows")
			st.dataframe(df.head())

			st.markdown("**Target column:** {}".format(target_col))

			st.markdown("**Distribution of target**")
			fig, ax = plt.subplots(figsize=(6, 3))
			try:
				sns.countplot(x=target_col, data=df, palette="Set2", ax=ax)
				ax.set_title("Label distribution")
			except Exception:
				df[target_col].value_counts().plot(kind='bar', ax=ax)
			st.pyplot(fig)

		with st.expander("Feature Distributions", expanded=False):
			num_feats = numeric_cols
			if num_feats:
				n = len(num_feats)
				cols_per_row = 3
				rows = (n + cols_per_row - 1) // cols_per_row
				fig, axes = plt.subplots(rows, cols_per_row, figsize=(cols_per_row * 4, rows * 3))
				axes = np.array(axes).reshape(-1)
				for i, feat in enumerate(num_feats):
					sns.histplot(df[feat].dropna(), kde=True, ax=axes[i], color=sns.color_palette("Set2")[i % 8])
					axes[i].set_title(feat)
				# hide unused axes
				for j in range(i + 1, len(axes)):
					axes[j].set_visible(False)
				plt.tight_layout()
				st.pyplot(fig)
			else:
				st.info("No numeric features to show histograms.")

	with col2:
		st.markdown("## Prediction")
		if predict_btn:
			# Build input vector in same order as numeric_cols
			input_vals = [sliders[c] for c in numeric_cols]
			input_df = pd.DataFrame([input_vals], columns=numeric_cols)
			model = model_data["model"]
			le = model_data["le"]
			pred = model.predict(input_df)[0]
			if le is not None:
				pred_label = le.inverse_transform([int(pred)])[0]
			else:
				pred_label = pred

			st.success(f"Predicted: {pred_label}")
			if hasattr(model, "predict_proba"):
				probs = model.predict_proba(input_df)[0]
				classes = model.classes_
				prob_df = pd.DataFrame({"class": classes, "prob": probs})
				st.table(prob_df.sort_values("prob", ascending=False).reset_index(drop=True))

		else:
			st.info("Set feature values in the sidebar and click Predict.")

		with st.expander("Model Performance", expanded=True):
			st.write(f"**Accuracy:** {model_data['acc']:.3f}")
			st.write("**Classification Report:**")
			report_df = pd.DataFrame(model_data['report']).transpose()
			st.dataframe(report_df)

		with st.expander("Feature Importances", expanded=False):
			fi = model_data["feature_importances"]
			if fi is not None and not fi.empty:
				st.bar_chart(fi)
			else:
				st.info("Feature importances not available.")


if __name__ == "__main__":
	main()

