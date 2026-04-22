from ChatGPT import ChatGPT
import json
import pandas as pd

# Avalia os modelos gerados a partir do treinamento com dados dos Estados Unidos   
class TesteFineTuning(ChatGPT):
    def __init__(self, qtd_rodadas, model, num_teste, versao_ft, qtd_registros=None ):
        super().__init__(qtd_rodadas, qtd_registros, model)
        self.num_teste = num_teste
        self.versao_ft = versao_ft
      
    
    def cria_prompt(self, linha):

        prompt = f""" Os dados a seguir, no formato JSON, são de uma linha licitação. Analise se esse registro caracteriza uma situação de conluio.
        {linha} \n"""
        prompt = prompt + f"""Responda 0 para não e 1 para sim. \n"""
        return prompt
    
    def salva_prompt(self, prompt, rodada):
        # Salva o prompt para avaliação posterior
        with open(f"./prompts/ChatGPT/finetuning_v{self.versao_ft}_T{self.num_teste}_R{rodada}.txt","a", encoding="utf-8") as file:
            file.write(prompt)
        

    def get_gpt_prediction(self,prompt):

        response = self.client.chat.completions.create(
            model = self.model, messages = [{'role':'user', 'content': prompt}])
        return response.choices[0].message.content.strip()
        

    def executa(self):
    
        for i in range(1,self.qtd_rodadas+1):

            print(f'Iniciando rodada {i}')
            
            # Carrega o X_test para obter os dados que serão enviados no prompt
            self.X_test = pd.read_pickle(f'pickle/finetuning_chatgpt_v{self.versao_ft}_X_test.pickle')
            
            r = 1
            # Envia uma linha por vez para o GPT analisar
            for row in self.X_test.itertuples(index=False, name=None):
                print(f'Registro {r}')
                linha = self.add_lines_us_json(row)
                prompt = self.cria_prompt({json.dumps(linha, indent=4, ensure_ascii=False)})
                self.salva_prompt(prompt=prompt, rodada=i)
                # Realiza a consulta ao ChatGPT e salva a resposta                
                resposta = self.get_gpt_prediction(prompt)
                # Salva o resultado. Cria um arquivo para cada rodada
                with open(f"./respostas/ChatGPT/finetuning_v{self.versao_ft}_t{self.num_teste}_R{i}.txt","a", encoding="utf-8") as file:
                    file.write(resposta)
                    file.write(',')
                r = r + 1
                  
            # Apaga a vírgula ao final da resposta do último prompt
            with open(f"respostas/ChatGPT/finetuning_v{self.versao_ft}_T{self.num_teste}_R{i}.txt", "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content.endswith(","):
                content = content[:-1]
            with open(f"respostas/ChatGPT/finetuning_v{self.versao_ft}_T{self.num_teste}_R{i}.txt", "w", encoding="utf-8") as f:
                f.write(content)

            print(f'Fim da rodada {i}')


if __name__ == '__main__':
    # Avalia os modelos gerados a partir do treinamento com dados dos Estados Unidos    
    # V5: ft:gpt-4o-mini-2024-07-18:personal:conluio-v5:BJS36BSg
    # V8: ft:gpt-4o-mini-2024-07-18:personal:conluio-v8:ByiJFTZH
    # V9: ft:gpt-4o-mini-2024-07-18:personal:conluio-v9:ByiBjex4
    # V10: ft:gpt-4o-mini-2024-07-18:personal:conluio-v10:CWQltLeB
    # V11: ft:gpt-4o-mini-2024-07-18:personal:conluio-v11:CWRrEdn9
    # V12: ft:gpt-4o-mini-2024-07-18:personal:conluio-v12:CWTqi3kp
    # V13: ft:gpt-4o-mini-2024-07-18:personal:conluio-v13:CXTcWDfo
    # V14: ft:gpt-4o-mini-2024-07-18:personal:conluio-v14:CXUg13RC
    # V16: ft:gpt-4o-mini-2024-07-18:personal:conluio-v16:CXVfwnvo
    # V17: ft:gpt-4o-mini-2024-07-18:personal:conluio-v17:CXVi5VQb

    # V24: ft:gpt-4o-mini-2024-07-18:personal:conluio-v24:CfbkDq8p
    # V25: ft:gpt-4o-mini-2024-07-18:personal:conluio-v25:Cfbq4y3J
    # V26: ft:gpt-4o-mini-2024-07-18:personal:conluio-v26:CfbnN8mX
    # V27: ft:gpt-4o-mini-2024-07-18:personal:conluio-v27:CfcKwimS
    # V28: ft:gpt-4o-mini-2024-07-18:personal:conluio-v28:CfcICYAc
    # V29: ft:gpt-4o-mini-2024-07-18:personal:conluio-v29:CfllSmB6
    # V30: ft:gpt-4o-mini-2024-07-18:personal:conluio-v30:CflxEnpP
    # V31: ft:gpt-4o-mini-2024-07-18:personal:conluio-v31:Cfm3YpA4
    # V32: ft:gpt-4o-mini-2024-07-18:personal:conluio-v32:CfpUlsrr
    # V33: ft:gpt-4o-mini-2024-07-18:personal:conluio-v33:CfpLgEOC
    avaliador = TesteFineTuning(qtd_rodadas=1, model='ft:gpt-4o-mini-2024-07-18:personal:conluio-v33:CfpLgEOC',
                                num_teste=1, versao_ft=33)
    avaliador.executa()
    
