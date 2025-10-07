"""
 Training Script Gemma-3-4B
"""

import torch
from collections import defaultdict
from transformers import TrainerCallback
from unsloth import FastModel, is_bfloat16_supported
from unsloth.chat_templates import get_chat_template, train_on_responses_only
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset
from huggingface_hub import login

def setup_environment():
    """Environment und Authentifizierung - nur wenn nötig"""
    try:
        from huggingface_hub import whoami
        whoami()
        print("✅ Already logged in to HuggingFace")
    except:
        login("")
        print("✅ Logged in to HuggingFace")

def convert_to_conversations_format(example):
    """Globale Funktion für Conversation Format - einmal definiert, überall verwendet"""
    question = example["question"]
    choices = example["choices"]
    correct_index = example["answer"]
    choice_letters = ["A", "B", "C", "D"]

    choices_text = "\n".join(
        f"{choice_letters[i]}: {choice}" for i, choice in enumerate(choices)
    )

    prompt = (
        f"Question:\n{question}\n\n"
        f"Choices:\n{choices_text}\n\n"
        "Please answer with exactly ONE of the letters: A, B, C, or D.\n"
        "Do NOT include any explanations, additional text, or punctuation.\n"
        "Your answer should be a single uppercase letter corresponding to the correct choice."
    )
    response = choice_letters[correct_index]

    return {
        "conversations": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    }

def load_and_prepare_data():
    """Dataset laden und vorbereiten"""
    dataset = load_dataset("NiBaWi/mmlu-NEW")
    
    def formatting_prompts_func(examples):
        convos = examples["conversations"]
        return {"formatted_conversations": convos}
    
    # ← Verwendet die globale Funktion
    dataset = dataset.map(convert_to_conversations_format, num_proc=4)
    dataset = dataset.map(formatting_prompts_func, batched=True, num_proc=4)
    
    return dataset

def create_domain_questions(dataset):
    """Erstellt Domain-zu-Fragen-Mapping basierend auf der 'domain'-Spalte im Datensatz."""
    domain_questions = defaultdict(list)
    for example in dataset["test"]:
        domain = example.get("domain")
        if domain:
            domain_questions[domain].append(example)
    return domain_questions

class MCAccuracyCallback(TrainerCallback):
    def __init__(self, domain_questions, tokenizer, eval_frequency="epoch", sample_size=50, eval_before_training=True):
        self.domain_questions = domain_questions
        self.tokenizer = tokenizer
        self.eval_frequency = eval_frequency
        self.step_interval = 500
        self.sample_size = sample_size
        self.best_accuracy = 0.0
        self.final_eval = True
        self.eval_before_training = eval_before_training
        self.has_run_initial_eval = False

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.eval_before_training and not self.has_run_initial_eval:
            self.run_evaluation(model, "📋 BASELINE (Before Training)", state.global_step)
            self.has_run_initial_eval = True
    
    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if self.eval_frequency == "epoch":
            self.run_evaluation(model, f"Epoch {int(state.epoch)}", state.global_step)
    
    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self.eval_frequency == "steps" and state.global_step % self.step_interval == 0:
            self.run_evaluation(model, f"Step {state.global_step}", state.global_step)

    #def on_train_end(self, args, state, control, model=None, **kwargs):
    #   if self.final_eval:
    #       self.run_evaluation(model, "🎯 FINAL EVALUATION", state.global_step)
    
    def run_evaluation(self, model, prefix, global_step):
        print(f"\n=== {prefix} - Starting MC Evaluation ===")
        
        model.eval()
        total_correct_answers = 0
        total_questions = 0
        domain_accuracies = {}
        
        try:
            for i, (domain, questions) in enumerate(self.domain_questions.items(), 1):
                if not questions:
                    continue
                    
                sample_size = min(self.sample_size, len(questions))
                questions_sample = questions[:sample_size]
                correct_answers = 0
                
                print(f"[{i}/{len(self.domain_questions)}] Evaluating {domain}... ", end="", flush=True)
                
                for x in questions_sample:
                    try:
                        formatted_data = convert_to_conversations_format(x)
                        user_message = formatted_data['conversations'][0]['content']
                        expected_response = formatted_data['conversations'][1]['content']
                        
                        messages = [{"role": "user", "content": user_message}]
                        
                        text = self.tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True,
                        )
                        
                        inputs = self.tokenizer(text, return_tensors="pt").to(model.device)
                        
                        with torch.no_grad():
                            outputs = model.generate(
                                **inputs,
                                max_new_tokens=1,
                                temperature=0.0,
                                do_sample=False,
                                pad_token_id=self.tokenizer.eos_token_id,
                            )
                        
                        decoded_output = self.tokenizer.decode(
                            outputs[0][inputs['input_ids'].shape[1]:],
                            skip_special_tokens=True
                        ).strip()
                        
                        if decoded_output.upper() == expected_response.upper():
                            correct_answers += 1

                        # 🔥 WICHTIG: Memory cleanup nach jedem Sample
                        del inputs, outputs
                        torch.cuda.empty_cache()
                            
                    except Exception as e:
                        continue
                
                # Domain-Ergebnisse berechnen und speichern
                domain_accuracy = correct_answers / sample_size if sample_size > 0 else 0
                domain_accuracies[f"mc_accuracy/{domain}"] = domain_accuracy
                print(f"{correct_answers}/{sample_size} = {domain_accuracy:.1%}")
                
                total_questions += sample_size
                total_correct_answers += correct_answers
            
            # Gesamt-Ergebnisse
            if total_questions > 0:
                overall_accuracy = total_correct_answers / total_questions
                print(f"\n{prefix} - Overall MC Accuracy: {total_correct_answers}/{total_questions} = {overall_accuracy:.1%}")
                
                
                # Best Accuracy Tracking
                if overall_accuracy > self.best_accuracy:
                    self.best_accuracy = overall_accuracy
                    print(f"🎉 New best accuracy: {overall_accuracy:.1%}")
                else:
                    print(f"📊 Best so far: {self.best_accuracy:.1%}")
                
        except Exception as e:
            print(f"Error during evaluation: {e}")
        
        finally:
            print("=" * 50)            
            model.train()
            

# Haupt-Training Funktion für Sweep
def train_model_sweep(config=None):
    """Training Funktion"""
            
    # Data
    dataset = load_and_prepare_data()
    domain_questions = create_domain_questions(dataset)
            
    # Model Loading
    model, tokenizer = FastModel.from_pretrained(
        model_name="unsloth/gemma-3-4b-it",
        max_seq_length=2048,
        load_in_4bit=True,
        load_in_8bit=False,
        full_finetuning = False,
        )
            
    # Chat Template
    tokenizer = get_chat_template(tokenizer, chat_template="gemma-3")
            
# Text Formatting
    def formatting_prompts_func(examples):
        convos = examples["formatted_conversations"]
        texts = [
            tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            ).removeprefix('<bos>') 
            for convo in convos
        ]
        return {"text": texts}
    
    dataset = dataset.map(formatting_prompts_func, batched=True,  num_proc=4)
    
    # PEFT Model - jetzt mit Sweep-Parametern
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=config["lora_r"],
        lora_alpha=(config["lora_r"] * config["lora_alpha"]), # r * alpha 
        lora_dropout=0.05,
        bias="none",
        random_state=3407,
        use_rslora=False,
        use_dora=False,
    )
    
    # Callback
    mc_callback = MCAccuracyCallback(domain_questions, tokenizer, sample_size=10)

    batch_config = config["batch_config"]
    per_device_batch_size = batch_config["per_device_train_batch_size"]
    grad_accumulation = batch_config["gradient_accumulation_steps"]
    
    # Trainer 
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset[config["dataset_name"]],
        eval_dataset=dataset["test"],
        callbacks=[mc_callback],
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=per_device_batch_size,  
            gradient_accumulation_steps=grad_accumulation,  
            num_train_epochs=config["num_train_epochs"],
            learning_rate=config["learning_rate"],
            bf16=is_bfloat16_supported(),
            fp16=not is_bfloat16_supported(),
            warmup_ratio=0.05, 
            logging_steps=10,
            optim="adamw_8bit", 
            weight_decay=0.01,  
            lr_scheduler_type="linear",  
            seed=3407,
            report_to="none",
            eval_strategy="epoch",
            eval_accumulation_steps=2,
            per_device_eval_batch_size=16,
            fp16_full_eval=True,
            dataset_num_proc=2,
        ),
    )
    
    # Training
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<start_of_turn>user\n",
        response_part="<start_of_turn>model\n",
        num_proc=2,
    )

    trainer.train()
           

def main():
    """Hauptfunktion mit Sweep Configuration"""
    
    config = {
        "dataset_name": "train_2000",
        "lora_r": 16,
        "lora_alpha": 1.5,
        "learning_rate": 5e-6,
        "num_train_epochs": 6,
        "batch_config": {"per_device_train_batch_size": 8, "gradient_accumulation_steps": 2},
    }

    setup_environment()
    train_model_sweep(config)
    
    print("✅ RUN completed!")

if __name__ == "__main__":
    main()