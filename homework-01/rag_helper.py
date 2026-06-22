INSTRUCTIONS = '''
Your task is to answer questions from the course participants
based on the provided context.

Use the context to find relevant information and provide accurate
answers. If the answer is not found in the context,
respond with "I don't know."
'''

PROMPT_TEMPLATE = '''
QUESTION: {question}

CONTEXT:
{context}
'''.strip()

try:
    import tiktoken
except Exception:
    tiktoken = None


class RAGBase:

    def __init__(
        self,
        index,
        llm_client,
        instructions=INSTRUCTIONS,
        prompt_template=PROMPT_TEMPLATE,
        model='gemini-2.5-flash'
    ):
        self.index = index
        self.llm_client = llm_client
        self.instructions = instructions
        self.prompt_template = prompt_template
        self.model = model
        self.last_response = None
        self.last_usage = None

    def search(self, query, num_results=5):
        boost_dict = {'content': 3.0, 'filename': 0.5}

        try:
            return self.index.search(
                query,
                num_results=num_results,
                boost_dict=boost_dict,
            )
        except Exception:
            return self.index.search(query, num_results=num_results)

    def build_context(self, search_results, max_lines=8):
        lines = []
        for doc in search_results:
            fname = doc.get('filename', '<unknown>')
            content = doc.get('content', '') or ''
            excerpt = '\n'.join(content.splitlines()[:max_lines]).strip()
            lines.append(f'File: {fname}')
            if excerpt:
                lines.append(excerpt)
            lines.append('')
        return '\n'.join(lines).strip()

    def build_prompt(self, query, search_results):
        context = self.build_context(search_results)
        return self.prompt_template.format(
            question=query, context=context
        )
        
    def _get_encoder(self, model=None):
        if tiktoken:
            try:
                return tiktoken.encoding_for_model(model or self.model)
            except Exception:
                return tiktoken.get_encoding("cl100k_base")
        return None

    def estimate_tokens(self, text, model=None):
        enc = self._get_encoder(model)
        if enc:
            return len(enc.encode(text))
        return max(1, int(len(text) / 4))

    def estimate_prompt_tokens(self, query, search_results=None):
        if search_results is None:
            search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        return self.estimate_tokens(prompt)

    def estimate_and_verify_prompt_tokens(self, query, search_results=None):
        if search_results is None:
            search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        estimated = self.estimate_tokens(prompt)

        provider_tokens = None
        counts = self.get_last_token_counts()
        if counts and isinstance(counts, dict):
            provider_tokens = int(counts.get("input_tokens") or 0)

        return {
            "estimated_input_tokens": int(estimated),
            "provider_input_tokens": provider_tokens,
        }

    def get_last_token_counts(self):
        u = self.last_usage
        if not u:
            return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}

        input_tokens = getattr(u, 'prompt_token_count', 0)
        output_tokens = getattr(u, 'candidates_token_count', 0)
        total_tokens = getattr(u, 'total_token_count', input_tokens + output_tokens)

        return {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
        }

    def estimate_cost(self, input_tokens, output_tokens=0, input_price_per_million=0.075, output_price_per_million=0.30):
        input_price = input_price_per_million / 1_000_000
        output_price = output_price_per_million / 1_000_000
        return input_tokens * input_price + (output_tokens or 0) * output_price

    def llm(self, prompt):
        response = self.llm_client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={"system_instruction": self.instructions},
        )

        self.last_response = response

        usage = None
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            usage = response.usage_metadata
            
        self.last_usage = usage

        return response.text

    def get_last_response(self):
        return self.last_response

    def get_last_usage(self):
        return self.last_usage

    def get_token_usage(self, response):
        if hasattr(response, 'usage_metadata'):
            return response.usage_metadata
        return None
    
    def rag(self, query, return_usage=False):
        search_results = self.search(query)
        prompt = self.build_prompt(query, search_results)
        answer = self.llm(prompt)
        if return_usage:
            return answer, self.last_usage
        return answer