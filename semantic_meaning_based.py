from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

# Initialize Groq LLM
model = ChatGroq(model="llama-3.1-8b-instant")

# Prompt to make Groq split text semantically
prompt = PromptTemplate(
    template="""
Split the following text into semantically meaningful chunks.
Return each chunk as a separate item in a list.
Text:
{text}
""",
    input_variables=["text"]
)

parser = StrOutputParser()

# Chain: prompt → model → parser
chain = prompt | model | parser

sample_text = """
Farmers were working hard in the fields, preparing the soil and planting seeds for the next season. 
The sun was bright, and the air smelled of earth and fresh grass. 
The Indian Premier League (IPL) is the biggest cricket league in the world. People all over the world watch the matches and cheer for their favourite teams.

Terrorism is a big danger to peace and safety. It causes harm to people and creates fear in cities and villages. 
When such attacks happen, they leave behind pain and sadness. 
To fight terrorism, we need strong laws, alert security forces, and support from people who care about peace and safety.
"""

result = chain.invoke({"text": sample_text})

print("Semantic Chunks (by Groq):")
print(result)
