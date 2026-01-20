# AnRouter

## 🌟 Introduction

In multi-agent systems, the ability to select the appropriate agent(s) to handle a user query is a key determinant of overall system performance.

AnRouter is a reasoning-centric multi-intent routing module whose primary role is to perform agent routing in multi-agent systems.
Beyond agent routing, AnRouter can be applied to any intent-routing scenario, including agent skill selection.

The main advantages of AnRouter include:

+ Designed specifically for real-world enterprise applications
+ Supports dynamic onboarding of new agents (intents) New agents can be added simply by appending their descriptions, without retraining
+ Provides transparent and interpretable routing decisions, improving explainability, robustness, and cross-domain generalization, and making post-deployment bad-case analysis easier
+ Effectively resolves agent conflicts caused by overlapping responsibilities, leading to higher-quality final responses. When multiple agents are applicable, AnRouter preserves all relevant agents. Each downstream agent generates its own response, and a Refining Agent subsequently merges these outputs into a single final answer


## 🔧 How to use

### Deploy with vLLM
Configure the model in config/llm_config.toml.
AnRouter supports any LLM, and we recommend using vLLM for deployment when evaluating or serving the router.

See example.py:
```python
from llm_client import completion
from prompt import router_prompt
from utils import load_config

agents = load_config('config/hwu64_config.xml')
query = "Can you recommend any pub in mg road"

prompt = router_prompt.format(agents=agents) + 'user:' + query
message = [{'role': 'user', 'content': prompt}]
response = completion(message)
print(response)
```

### Use HuggingFace

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from prompt import router_prompt
from utils import load_config

tokenizer = AutoTokenizer.from_pretrained("Router/Model")
model = AutoModelForCausalLM.from_pretrained("Router/Model", device_map="auto")

agents = load_config('config/hwu64_config.xml')
query = "Can you recommend any pub in mg road"
prompt = router_prompt.format(agents=agents) + 'user:' + query

messages = [{"role": "user", "content": prompt}]
encoding = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=False,
    return_tensors="pt"
)

outputs = model.generate(encoding.to(model.device), max_new_tokens=2048)
output_text = tokenizer.decode(outputs[0])
print(output_text)
```

### Evaluate

We provide an evaluation script for four open-source benchmark datasets.

```shell
bash run_eval.sh
```

### Generate Agent Descriptions

If you want to use AnRouter on your own dataset, you need to provide agent descriptions. The required format is defined in `config/xxx_config.xml`.
You can generate agent descriptions using an LLM via generate_agent_desc.py, or write them manually.
```shell
python generate_agent_desc.py --dataset hwu64 --limit 50
```

### Refining Agent
The Refining Agent merges outputs from multiple agents into a single final response. For a complete example, see example.py.

```python
from llm_client import completion
from prompt import refine_prompt

answer_str = ''
for intent in intent_list:
    print('executing intent: ', intent)
    agent_result = agent(query, intent)
    answer_str += f'# The answer of {intent}\n{agent_result}\n'
prompt = refine_prompt.format(query=query, answer=answer_str)
message = [{'role': 'user', 'content': prompt}]
response = completion(message)
```