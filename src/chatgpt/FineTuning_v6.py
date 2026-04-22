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
                linha = self.add_lines_suica_ticino(row)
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
    # Avalia os modelos gerados a partir do treinamento com dados do dataset Suíça Ticino    
    
    # v46: ft:gpt-4o-mini-2024-07-18:personal:conluio-v46:CoVTDWaS
    # v47: ft:gpt-4o-mini-2024-07-18:personal:conluio-v47:CoVSfi38
    # v48 ft:gpt-4o-mini-2024-07-18:personal:conluio-v48:CoVYcv70
    # v49 'ft:gpt-4o-mini-2024-07-18:personal:conluio-v49:CoVYrKAf'
    # v50: ft:gpt-4o-mini-2024-07-18:personal:conluio-v50:CoVUV7Fr
    # v51: ft:gpt-4o-mini-2024-07-18:personal:conluio-v51:CoYGyE6T
    # v52: ft:gpt-4o-mini-2024-07-18:personal:conluio-v52:CoYasBM9
    # v53: ft:gpt-4o-mini-2024-07-18:personal:conluio-v53:CoYaxOzf
    # v54: ft:gpt-4o-mini-2024-07-18:personal:conluio-v54:CoYb5yvG
    # v55: ft:gpt-4o-mini-2024-07-18:personal:conluio-v55:CoYbA495
    avaliador = TesteFineTuning(qtd_rodadas=1, model='ft:gpt-4o-mini-2024-07-18:personal:conluio-v51:CoYGyE6T',
                                num_teste=1, versao_ft=51)
    avaliador.executa()
    
