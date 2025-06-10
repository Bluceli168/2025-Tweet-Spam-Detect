import streamlit as st
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification
import time

# -----------------------------
# Language switcher
language = st.sidebar.selectbox("Select Language / 选择语言", ["English", "中文"])
is_english = language == "English"

# -----------------------------
# Page title
st.title("Tweet Spam Detector (BERT Model)")

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Load model
@st.cache_resource
def load_model():
    model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)
    checkpoint = torch.load("trained_model_checkpoint.pth", map_location=torch.device('cpu'))
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model

model = load_model()

# -----------------------------
# Single tweet prediction
st.header("Single Tweet Prediction" if is_english else "单条 Tweet 检测")

user_input = st.text_area(
    "Enter tweet text below:" if is_english else "请输入 Tweet 内容：",
    height=100
)

if st.button("Predict this Tweet" if is_english else "检测这条 Tweet"):
    if not user_input.strip():
        st.warning("Please enter some text before clicking the button." if is_english else "请输入内容后再点击检测按钮。")
    else:
        start_time = time.time()

        inputs = tokenizer(user_input, return_tensors="pt", padding=True, truncation=True, max_length=128)
        with torch.no_grad():
            outputs = model(**inputs)
            probs = F.softmax(outputs.logits, dim=1)
            predicted_class = torch.argmax(probs).item()
            confidence = probs[0][predicted_class].item()

        end_time = time.time()
        duration = end_time - start_time

        label = "Spam (Scam)" if is_english else "Spam（诈骗）"
        label = "Ham (Normal)" if predicted_class == 0 else label

        st.subheader("Prediction Result:" if is_english else "预测结果：")
        st.success(label)
        st.write(f"Confidence: {confidence:.4f}" if is_english else f"预测置信度：{confidence:.4f}")
        st.info(f"Time used: {duration:.2f} seconds" if is_english else f"耗时：{duration:.2f} 秒")

# -----------------------------
# Batch tweet prediction
st.header("Batch Tweet Prediction (Upload CSV)" if is_english else "批量 Tweet 检测（上传 CSV）")

st.markdown(
    "**The uploaded CSV file must contain a column named `SMS`, each row is one tweet.**"
    if is_english else
    "**请注意：上传的 CSV 文件必须包含一列名为 `SMS`，每行对应一条 Tweet 文本。**"
)

uploaded_file = st.file_uploader(
    "Upload CSV File" if is_english else "上传 CSV 文件", type=["csv"]
)

if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)

        if 'SMS' not in df.columns:
            st.error("Error: No column named 'SMS' found in the file." if is_english else "错误：CSV 文件中未找到名为 'SMS' 的列。请检查后重新上传。")
        else:
            st.success(
                f"Successfully loaded {len(df)} tweets. Starting prediction..."
                if is_english else
                f"成功读取 {len(df)} 条 Tweet，正在进行批量预测..."
            )

            start_time = time.time()

            texts = df['SMS'].astype(str).tolist()
            inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)

            with torch.no_grad():
                outputs = model(**inputs)
                probs = F.softmax(outputs.logits, dim=1)
                predicted_classes = torch.argmax(probs, dim=1).tolist()
                confidences = probs.max(dim=1).values.tolist()

            end_time = time.time()
            duration = end_time - start_time

            df['Prediction'] = [
                "Spam (Scam)" if is_english else "Spam（诈骗）"
                if p == 1 else
                "Ham (Normal)" if is_english else "Ham（正常）"
                for p in predicted_classes
            ]
            df['Confidence'] = [round(c, 4) for c in confidences]

            st.subheader("Prediction Preview (first 10 rows)" if is_english else "批量预测结果预览（前10条）：")
            st.dataframe(df[['SMS', 'Prediction', 'Confidence']].head(10))

            st.info(f"Time used: {duration:.2f} seconds" if is_english else f"总耗时：{duration:.2f} 秒")

            csv_download = df.to_csv(index=False).encode('utf-8-sig')
            st.download_button(
                "Download Full Results as CSV" if is_english else "下载完整预测结果 CSV",
                data=csv_download,
                file_name="tweet_predictions.csv",
                mime='text/csv'
            )

    except Exception as e:
        st.error(f"File error: {str(e)}" if is_english else f"文件读取或处理失败：{str(e)}")
