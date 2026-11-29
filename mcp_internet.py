import httpx
import feedparser
from mcp.server.fastmcp import FastMCP

# Inicializa o servidor MCP
mcp = FastMCP("InternetDataServer")

@mcp.tool()
async def obter_clima_rio() -> str:
    """Retorna a previsão do tempo e temperatura atual no Rio de Janeiro."""
    # Coordenadas do Rio de Janeiro (Lat: -22.9068, Lon: -43.1729)
    url = "https://open-meteo.com"
    params = {
        "latitude": -22.9068,
        "longitude": -43.1729,
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
        "timezone": "America/Sao_Paulo"
    }
    
    async with httpx.AsyncClient() as client:
        resp = await client.get(url, params=params, timeout=10.0)
        resp.raise_for_status()
        dados = resp.json().get("current", {})

    temp = dados.get("temperature_2m")
    umidade = dados.get("relative_humidity_2m")
    vento = dados.get("wind_speed_10m")

    return (
        f"Clima atual no Rio de Janeiro:\n"
        f"- Temperatura: {temp}°C\n"
        f"- Umidade: {umidade}%\n"
        f"- Vento: {vento} km/h"
    )

@mcp.tool()
def obter_noticias_financeiras(limite: int = 5) -> str:
    """Busca as principais notícias financeiras e do mercado econômico atual."""
    url_rss = "https://infomoney.com.br"
    feed = feedparser.parse(url_rss)
    
    if not feed.entries:
        return "Não foi possível obter notícias financeiras no momento."

    noticias = []
    for entry in feed.entries[:limite]:
        noticias.append(f"- {entry.title} ({entry.link})")

    return "Últimas Notícias Financeiras:\n" + "\n".join(noticias)

@mcp.tool()
def obter_noticias_cidade(cidade: str = "Rio de Janeiro", limite: int = 5) -> str:
    """Busca as notícias mais recentes de uma cidade específica (padrão: Rio de Janeiro)."""
    query = cidade.replace(" ", "+")
    url_rss = f"https://google.com{query}&hl=pt-BR&gl=BR&ceid=BR:pt-419"
    feed = feedparser.parse(url_rss)

    if not feed.entries:
        return f"Nenhuma notícia encontrada para {cidade}."

    noticias = []
    for entry in feed.entries[:limite]:
        noticias.append(f"- {entry.title}")

    return f"Últimas Notícias de {cidade}:\n" + "\n".join(noticias)

if __name__ == "__main__":
    mcp.run()
