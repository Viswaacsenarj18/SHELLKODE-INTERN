import google.generativeai as genai

genai.configure(api_key="AIzaSyCsn9XQhAtCGOYlRRYeV64bo4lkErro8Ng")

model = genai.GenerativeModel("models/gemini-flash-latest")

response = model.generate_content("Say hello in simple English")

print(response.text)
