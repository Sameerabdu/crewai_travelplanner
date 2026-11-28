import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, LLM

load_dotenv()

city = input("Which city? ")

my_llm = LLM(
    model=os.getenv("MODEL", "openai/gpt-4o-mini"),
    temperature=0.7,
)

planner = Agent(
    role="Local City Travel Planner",
    goal="Recommend 3 high-value, medium-budget places to visit in a given city for first-time travelers.",
    backstory="You are a seasoned travel planner who has organized over 100 customized city itineraries. You specialize in finding memorable cultural and scenic spots that deliver great experiences without luxury-tier prices, and you always include a practical timing tip.",
    llm=my_llm,
    verbose=True,
)

task = Task(
    description="Suggest exactly 3 medium-budget places to visit in {city} for a short trip, including a brief highlight and one practical visitor tip for each.",
    expected_output="A numbered list of 3 places with a short highlight and practical tip for each, no extra essay.",
    agent=planner,
)

crew = Crew(
    agents=[planner],
    tasks=[task],
)

result = crew.kickoff(inputs={"city": city})
print(result)