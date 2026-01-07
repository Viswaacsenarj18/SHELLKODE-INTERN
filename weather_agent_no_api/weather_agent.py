import requests
import gradio as gr

def get_weather(city):
    if not city:
        return "❌ Please enter a city name"

    url = f"https://wttr.in/{city}?format=j1"
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()

        temperature = data["current_condition"][0]["temp_C"]
        condition = data["current_condition"][0]["weatherDesc"][0]["value"]
        humidity = data["current_condition"][0]["humidity"]

        return (
            f"🌍 City: {city}\n"
            f"🌡️ Temperature: {temperature} °C\n"
            f"☁️ Condition: {condition}\n"
            f"💧 Humidity: {humidity} %"
        )
    else:
        return "❌ Unable to fetch weather data"


with gr.Blocks(title="Weather Info Agent") as app:

    gr.Markdown(
        """
        # 🌦️ Weather Info Agent  
        Get real-time weather **without API key**
        """
    )

    city_input = gr.Textbox(
        label="Enter City Name",
        placeholder="Enter city"
    )

    with gr.Row():
        submit_btn = gr.Button("Submit", variant="primary")
        clear_btn = gr.Button("Clear")

    output_box = gr.Textbox(
        label="Weather Info",
        lines=5
    )

    submit_btn.click(
        fn=get_weather,
        inputs=city_input,
        outputs=output_box
    )

    clear_btn.click(
        fn=lambda: ("", ""),
        inputs=None,
        outputs=[city_input, output_box]
    )

app.launch()
