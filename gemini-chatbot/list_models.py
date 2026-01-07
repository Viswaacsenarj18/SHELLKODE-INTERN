import google.generativeai as genai

genai.configure(api_key="AIzaSyCsn9XQhAtCGOYlRRYeV64bo4lkErro8Ng")

for m in genai.list_models():
    print(m.name)
