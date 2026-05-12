import requests

WEATHER_API_URL = "https://api.openweathermap.org/data/2.5/weather"
FORECAST_API_URL = "https://api.openweathermap.org/data/2.5/forecast"

class WeatherService:
    def __init__(self, api_key: str):
        self.api_key = api_key

    def get_weather(self, city: str) -> dict:
        try:
            resp = requests.get(
                WEATHER_API_URL,
                params={"q": city, "appid": self.api_key, "units": "metric"},
                timeout=6,
            )
            resp.raise_for_status()
            data = resp.json()
            return {
                "city": data["name"],
                "temperature": round(data["main"]["temp"], 1),
                "feels_like": round(data["main"]["feels_like"], 1),
                "humidity": data["main"]["humidity"],
                "condition": data["weather"][0]["main"],
                "description": data["weather"][0]["description"].capitalize(),
                "wind_speed": round(data["wind"]["speed"] * 3.6, 1),
                "rain_probability": data.get("rain", {}).get("1h", 0),
                "success": True,
            }
        except requests.exceptions.ConnectionError:
            return {"success": False, "error": "No internet connection."}
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 401:
                return {"success": False, "error": "Invalid API key."}
            if e.response.status_code == 404:
                return {"success": False, "error": f"City '{city}' not found."}
            return {"success": False, "error": f"API error: {e.response.status_code}"}
        except Exception as e:
            return {"success": False, "error": str(e)}

    def get_forecast(self, city: str) -> list:
        try:
            resp = requests.get(
                FORECAST_API_URL,
                params={"q": city, "appid": self.api_key, "units": "metric", "cnt": 40},
                timeout=6,
            )
            resp.raise_for_status()
            data = resp.json()
            daily = {}
            for item in data["list"]:
                date = item["dt_txt"].split(" ")[0]
                if date not in daily:
                    daily[date] = {"temps": [], "humidity": [], "conditions": [], "rain": 0}
                daily[date]["temps"].append(item["main"]["temp"])
                daily[date]["humidity"].append(item["main"]["humidity"])
                daily[date]["conditions"].append(item["weather"][0]["main"])
                daily[date]["rain"] += item.get("rain", {}).get("3h", 0)
            result = []
            for date, vals in list(daily.items())[:5]:
                result.append({
                    "date": date,
                    "max_temp": round(max(vals["temps"]), 1),
                    "min_temp": round(min(vals["temps"]), 1),
                    "humidity": round(sum(vals["humidity"]) / len(vals["humidity"])),
                    "condition": max(set(vals["conditions"]), key=vals["conditions"].count),
                    "rain_mm": round(vals["rain"], 1),
                })
            return result
        except Exception:
            return []

    def get_farming_advice(self, weather: dict) -> list:
        advice = []
        temp = weather.get("temperature", 25)
        humidity = weather.get("humidity", 60)
        condition = weather.get("condition", "").lower()
        rain = weather.get("rain_probability", 0)

        if "rain" in condition or rain > 5:
            advice.append(("warning", "Rain detected. Avoid irrigation, spraying, and harvesting today."))
        if humidity > 85:
            advice.append(("warning", "Very high humidity. High risk of fungal diseases — monitor crops closely."))
        elif humidity > 70:
            advice.append(("info", "Elevated humidity. Watch for early signs of mildew or blight."))
        if temp > 40:
            advice.append(("error", "Extreme heat. Water crops immediately — heat stress can cause permanent yield loss."))
        elif temp > 35:
            advice.append(("warning", "High temperature. Increase irrigation frequency and mulch exposed soil."))
        elif temp < 5:
            advice.append(("error", "Frost risk. Cover sensitive crops with agro-net or straw mulch tonight."))
        elif temp < 12:
            advice.append(("warning", "Cold conditions. Delay sowing warm-season crops like rice and maize."))
        wind = weather.get("wind_speed", 0)
        if wind > 40:
            advice.append(("warning", "Strong winds. Avoid pesticide spraying — drift will reduce effectiveness."))
        if not advice:
            advice.append(("success", "Weather is favorable for most farming activities today."))
        return advice