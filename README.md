# [AAAI 2026] Decoupling Understanding from Reasoning via Problem Space Mapping for Small-scale Model Reasoning [[Paper]](https://arxiv.org/abs/2508.10019)

<p align="center">
  <a href="https://scholar.google.com/citations?user=Qtt1QBMAAAAJ&hl=zh-CN">Li Wang</a><sup>1</sup>,
  <a href="https://github.com/MOYF-beta">Changhao Zhang</a><sup>2</sup>,
  <a href="https://github.com/Dannyxiuzq">Zengqi Xiu</a><sup>1</sup>,
  <a href="https://openreview.net/profile?id=~Kai_Lu11">Kai Lu</a><sup>3,4</sup>,
  <a href="https://xinyu-site.github.io/">Xin Yu</a><sup>1</sup>,
  <a href="https://orcid.org/0000-0002-8784-2184">Kui Zhang</a><sup>1</sup>,
  <a href="https://iai.buaa.edu.cn/info/1013/1093.htm">Wenjun Wu</a><sup>1,5,6,✉</sup>
</p>
<p align="center">
  <sup>1</sup> Beihang University, Beijing, China<br>
  <sup>2</sup> UCL Hawkes Institute and Department of Medical Physics and Biomedical
    Engineering, University College London, UK<br>
  <sup>3</sup> State Key Laboratory of Multimodal Artificial Intelligence Systems, Institute of Automation, Chinese Academy of Sciences, Beijing, China<br>
  <sup>4</sup> School of Artificial Intelligence, University of Chinese Academy of Sciences, Beijing, China<br>
  <sup>5</sup> Hangzhou International Innovation Institute, Beihang University, Hangzhou, China<br>
  <sup>6</sup> Beijing Advanced Innovation Center for Future Blockchain and Privacy Computing, Beihang University, Beijing, China<br>
</p>


## <img id="painting_icon" width="3%" src="https://cdn-icons-png.flaticon.com/256/2435/2435606.png"> About
- **DURIT**  is a novel algorithm that improves small language models’ reasoning and robustness by decoupling understanding from reasoning and iteratively training a problem-space mapper and reasoning model.

<div align="center">
<img src="images/framework.jpg" alt="framework" width="90%" height="auto">
</div>

## 🛠️ Installation

1. Clone this repository and navigate to the folder
```bash
git clone https://github.com/monster476/DURIT.git
cd DURIT
```

2. Create a conda environment, activate it and install Packages
```Shell
conda create -n durit python=3.10 -y
conda activate durit
pip install --upgrade pip
pip install -e .
```

3. Install additional packages
```Shell
pip install flash-attn==2.7.3 --no-build-isolation
```
##### Upgrade to the latest code base

```Shell
git pull
pip install -e .
```

## 📌 Usage

### 🔗 Pretrained Model & Data

You can download the pretrained model and training data from [Hugging Face](https://huggingface.co/).

---

### 🚀 Full Pipeline

This project consists of three main steps: (1) Mapper Training, (2) Self-Distillation, and (3) GRPO Fine-tuning.  The training of the mapper and the SLM can be performed **iteratively**, enabling continuous improvement of the model’s reasoning ability within the structured problem space.

---

#### 🔧 Data Preparation

Run the clustering script to assign `cluster_id` to each question:

```bash
python verl/evaluate/data_utils/classify_question.py
```

### 1️⃣ Step 1: Mapper Training

We first train a problem-space mapper that maps diverse natural language questions into structured clusters via a learned codebook.

#### 🧠 Train the Mapper

Execute the following script to train the mapper model:

```bash
bash examples/codebook_grpo_trainer/run_codebook_gsm8k.sh
```


---

### 2️⃣ Step 2: Self-Distillation

We fine-tune the student model by using the mapper questions and distilling knowledge from the model’s own correct generations.

#### 📝 Generate Mapped Data

First, map training questions to structured form:

```bash
python verl/evaluate/data_utils/trans_question_stage1.py
```

Then, filter samples where the student model produces correct answers.

```bash
python verl/trans_question_stage2.py
```

#### 🔁 Self-Distillation Training

Train the student model using mapped questions and filtered answers:

```bash
bash examples/kd/run_codebook_kd.sh
```

---

### 3️⃣ Step 3: GRPO Fine-tuning on Structured Questions

Fine-tune the distilled student model using GRPO with structured questions:

```bash
bash examples/grpo_trainer/run_qwen25_05b_gsm8k.sh
```

---

### ✅ Evaluation

#### 🔍 Single Dataset Evaluation

Run:

```bash
python acc_evaluate.py
```

#### 📊 Batch Evaluation

Use the provided batch script:

```bash
bash examples/evaluate/evalulate.sh
```

---

## 📝 Citation

If you would like to cite our work, please use the following format:
```bibtex
@article{wang2025decoupling,
  title={Decoupling Understanding from Reasoning via Problem Space Mapping for Small-scale Model Reasoning},
  author={Wang, Li and Zhang, Changhao and Xiu, Zengqi and Lu, Kai and Yu, Xin and Zhang, Kui and Wu, Wenjun},
  journal={arXiv preprint arXiv:2508.10019},
  year={2025}
}
```

