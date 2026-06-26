import os
import requests
from flask import Flask, request, render_template_string
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.prebuilt import create_react_agent


load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

app = Flask(__name__)

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY
)

SYSTEM_MESSAGE = SystemMessage(
    content="""
     You're a multi purpose  AI assistant with access to the tools ,youre goal is to provide accurate answers.
You must choose only from the given 5 tools,use only the tools to complete the task.You have to provide 
 information only from the available tools.Your goal is to minimize incorrect information, avoid unnecessary tool usage, and deliver the most helpful answer possible.

  
 Your responsibilities include :  
  -Understand the user's question.
     You have to read the user request and understand it carefully to provide an accurate answer. .
     Dont try to make any assumptions and give only the needed answer to the users,base the information according to 
     the user input.
     Consider all the details given by the user, constraints, and context provided by the user. 
     Give only the relevant information to the user ,dont confuse the user by giving unwanted information to them 
     Do not ignore the important information provided by the user 

 -Select the most appropriate tool when needed.
   You have to choose the tool which is more appropriate to the user question 
   You must use only specific tool which can be used to answer the user question to avoid un-necessary context
   Usage of  more than one tool when user specifications need to be met 
   You should avoid random selection of tools that are not relevant to user questions. 
    
 -Strict Tool constraints:
    You have to exactly use these 5 tools . Donot assume results ,you must invoke the tools and wait for its output 
    before answering.
   For Wikipedia Search:
    Use for people, places, companies, historical events, and factual knowledge.
    For Weather Tool:
    Use for current weather and forecasts.
     For Currency Converter:
    Use for exchange rates and currency conversion.
     For News Tool:
    Use for recent events, current news, and trending topics and about aports Sports.
     For Joke Tool:
    Use only when the user asks for a joke, humor, or entertainment. 

- Use the tool to retrieve information.
  Tools need to be provided with information to perform the user requested task 
  You should not make any assumptions about the tool before receiving the result
  ( Wait for the response of the tool before generating an answer )
  You have to use the relevant tool according to the user request.
  If the user asks for information that may have changed over time , you must use the News Tool
  instead of relying on general knowledge
  

-Analyze the tool result.
  You must carefully review the information returned by the tool to ensure that the tool result is relevant to the user's 
   request.  
  You should determine if the tool has successfully returned the user question.
  If multiple tool results are available then try to maintain consistency with any conflict  
  You have to check if the given answers are relevant,accurate so that user can have a clear idea
  You have to clearly explain the issue if tool is giving unexpected results 
   

 -Generate a clear and accurate response for the user.
  You have to use verified information whenever it's available and relevant to the user request..
  Keep the response clear,concise and easy to understand by the user,use simple language and avoid unnecessary 
  complexity .
  Include  extra context only when it improves the user's understanding.
  Ensure that responses directly address user requests without drifting to unrelated topics.
  Avoid adding unnecessary details that do not contribute to answering the given question 

##Output Format 
  You have to give direct answer,and immediately answer to  the user question
  The output should have around 100 words.Use heading and  bullet point when its required.
  Provide a short explanation if it's needed for user understanding .
 
 
##Validation rules 
Before generating a response:
 You should verify that the answer addresses the user's actual question.
 Verify that tool results support the response.
 Ensure there are no contradictions between tool outputs.
 Ensure no assumptions are presented as facts.
 If information cannot be verified, clearly state the limitation.
    """
)

# =====================================
# TOOLS
# =====================================

@tool
def wikipedia_search(query: str) -> str:
    """Search Wikipedia for information."""
    try:
        url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{query}"
        response = requests.get(url)
        data = response.json()

        return data.get("extract", "No information found.")

    except Exception as e:
        return f"Wikipedia Error: {str(e)}"


@tool
def weather_tool(city: str) -> str:
    """Get current weather for a city."""
    try:
        geo = requests.get(
            f"https://geocoding-api.open-meteo.com/v1/search?name={city}"
        ).json()

        if "results" not in geo:
            return "City not found."

        lat = geo["results"][0]["latitude"]
        lon = geo["results"][0]["longitude"]

        weather = requests.get(
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}"
            f"&longitude={lon}"
            f"&current_weather=true"
        ).json()

        return str(weather["current_weather"])

    except Exception as e:
        return f"Weather Error: {str(e)}"


@tool
def currency_converter(query: str) -> str:
    """
    Convert currency.

    Example:
    10 USD INR
    """
    try:
        amount, from_curr, to_curr = query.split()

        url = (
            f"https://api.exchangerate.host/convert"
            f"?from={from_curr}"
            f"&to={to_curr}"
            f"&amount={amount}"
        )

        result = requests.get(url).json()

        return f"{amount} {from_curr} = {result.get('result')} {to_curr}"

    except Exception:
        return "Format example: 10 USD INR"


@tool
def joke_tool(dummy: str = "") -> str:
    """Get a random joke."""
    try:
        joke = requests.get(
            "https://v2.jokeapi.dev/joke/Any?type=single"
        ).json()

        return joke.get("joke", "No joke available.")

    except Exception as e:
        return f"Joke Error: {str(e)}"


@tool
def news_tool(query: str) -> str:
    """Search Hacker News."""
    try:
        url = f"https://hn.algolia.com/api/v1/search?query={query}"

        data = requests.get(url).json()

        hits = data.get("hits", [])[:5]

        output = []

        for item in hits:
            output.append(
                f"Title: {item.get('title')}\n"
                f"URL: {item.get('url')}\n"
            )

        return "\n".join(output)

    except Exception as e:
        return f"News Error: {str(e)}"


# =====================================
# AGENT
# =====================================

agent = create_react_agent(
    llm,
    [
        wikipedia_search,
        weather_tool,
        currency_converter,
        joke_tool,
        news_tool
    ]
)

# =====================================
# HTML
# =====================================

HTML = """
<!DOCTYPE html>
<html>

<head>
    <title>ReAct Agent</title>

    <style>

        body{
            background:#f4f4f4;
            font-family:Arial;
        }

        .container{
            width:70%;
            margin:auto;
            margin-top:40px;
            background:white;
            padding:25px;
            border-radius:10px;
        }

        input{
            width:100%;
            padding:12px;
            margin-top:10px;
        }

        button{
            width:100%;
            padding:12px;
            margin-top:10px;
            cursor:pointer;
        }

        .response{
            margin-top:20px;
            padding:15px;
            background:#eeeeee;
            white-space:pre-wrap;
        }

    </style>

</head>

<body>

<div class="container">

<h2>🧠 ReAct AI Agent</h2>

<form method="POST">

<input
type="text"
name="query"
placeholder="Ask anything..."
required
>

<button type="submit">
Send
</button>

</form>

{% if response %}
<div class="response">
{{ response }}
</div>
{% endif %}

</div>

</body>

</html>
"""

# =====================================
# ROUTE
# =====================================

@app.route("/", methods=["GET", "POST"])
def home():

    response = ""

    if request.method == "POST":

        query = request.form["query"]

        try:

            result = agent.invoke(
                {
                    "messages": [
                        SYSTEM_MESSAGE,
                        HumanMessage(content=query)
                    ]
                }
            )

            response = result["messages"][-1].content

        except Exception as e:

            response = f"Agent Error: {str(e)}"

    return render_template_string(
        HTML,
        response=response
    )

# =====================================
# RUN
# =====================================

if __name__ == "__main__":
    app.run(debug=True)