import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables
load_dotenv()

# Check if API key is set
if not os.getenv("GOOGLE_API_KEY"):
    print("Error: GOOGLE_API_KEY not found in environment variables")
    print("Please create a .env file with your Google API key")
    print("Get your key from: https://makersuite.google.com/app/apikey")
    exit(1)

# Initialize Gemini Language Model
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",  # or "gemini-1.5-pro" for more powerful model
    temperature=0,
    convert_system_message_to_human=True  # Gemini-specific setting
)

print("🤖 Using Google Gemini API")

# --- Basic Prompt Chaining Example ---
def basic_prompt_chain():
    """Simple two-step chain: Extract → Transform"""
    
    print("🔄 Running Basic Prompt Chain with Gemini...")
    
    # Step 1: Extract Information
    prompt_extract = ChatPromptTemplate.from_template(
        "Extract the technical specifications from the following text:\n\n{text_input}"
    )
    
    # Step 2: Transform to JSON
    prompt_transform = ChatPromptTemplate.from_template(
        "Transform the following specifications into a JSON object with 'cpu', 'memory', and 'storage' as keys:\n\n{specifications}"
    )
    
    # Build the Chain using LCEL
    extraction_chain = prompt_extract | llm | StrOutputParser()
    
    full_chain = (
        {"specifications": extraction_chain}
        | prompt_transform
        | llm
        | StrOutputParser()
    )
    
    # Test Input
    input_text = "The new MacBook Pro features an M3 Max chip with 12-core CPU, 32GB unified memory, and 1TB SSD storage."
    
    print(f"📝 Input: {input_text}")
    
    try:
        result = full_chain.invoke({"text_input": input_text})
        print(f"✅ Gemini Output: {result}")
        return result
    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# --- Research Chain with Gemini ---
def gemini_research_chain():
    """Multi-step research chain optimized for Gemini"""
    
    print("🔍 Running Research Chain with Gemini...")
    
    # Step 1: Question Breakdown
    breakdown_prompt = ChatPromptTemplate.from_template(
        """You are a research analyst. Break down this complex question into 3 specific sub-questions that need to be researched:

        Question: {question}
        
        Format your response as a numbered list of focused research questions."""
    )
    
    # Step 2: Research Planning
    plan_prompt = ChatPromptTemplate.from_template(
        """You are a research strategist. For each of these research questions, create a brief research approach:

        Research Questions: {sub_questions}
        
        For each question, specify:
        - What type of information to look for
        - Key areas to focus on
        - How to structure the findings"""
    )
    
    # Step 3: Answer Synthesis
    synthesis_prompt = ChatPromptTemplate.from_template(
        """You are a research writer. Using this research plan, provide a comprehensive answer to the original question:
        
        Original Question: {original_question}
        Research Plan: {research_plan}
        
        Write a well-structured response with clear sections and logical flow. Aim for 3-4 paragraphs."""
    )
    
    # Build chains
    breakdown_chain = breakdown_prompt | llm | StrOutputParser()
    plan_chain = plan_prompt | llm | StrOutputParser()
    synthesis_chain = synthesis_prompt | llm | StrOutputParser()
    
    def execute_research(question):
        print(f"📝 Research Question: {question}")
        
        try:
            # Step 1: Break down question
            sub_questions = breakdown_chain.invoke({"question": question})
            print(f"🎯 Sub-questions:\n{sub_questions}\n")
            
            # Step 2: Create research plan
            research_plan = plan_chain.invoke({"sub_questions": sub_questions})
            print(f"📋 Research Plan:\n{research_plan}\n")
            
            # Step 3: Synthesize answer
            final_answer = synthesis_chain.invoke({
                "original_question": question,
                "research_plan": research_plan
            })
            
            print(f"✅ Final Research Answer:\n{final_answer}")
            return {
                "sub_questions": sub_questions,
                "research_plan": research_plan,
                "final_answer": final_answer
            }
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    return execute_research

# --- Content Creation Chain ---
def content_creation_chain():
    """Content generation optimized for Gemini's capabilities"""
    
    print("✍️ Running Content Creation Chain with Gemini...")
    
    # Step 1: Topic Analysis and Ideas
    ideas_prompt = ChatPromptTemplate.from_template(
        """You are a content strategist. Generate 3 compelling article ideas about: {topic}

        For each idea, provide:
        - Catchy title
        - Brief description (1-2 sentences)
        - Target audience
        - Key value proposition

        Format as a numbered list."""
    )
    
    # Step 2: Detailed Outline Creation
    outline_prompt = ChatPromptTemplate.from_template(
        """You are a content planner. Create a detailed outline for the first article idea:

        Article Ideas: {ideas}
        
        Create an outline with:
        - Compelling introduction hook
        - 4-5 main sections with descriptive headings
        - 2-3 sub-points for each section
        - Strong conclusion with call-to-action
        
        Make it engaging and reader-focused."""
    )
    
    # Step 3: Introduction Writing
    intro_prompt = ChatPromptTemplate.from_template(
        """You are a skilled writer. Write an engaging introduction based on this outline:

        Outline: {outline}
        
        Write a 2-3 paragraph introduction that:
        - Hooks the reader immediately
        - Clearly states the problem/opportunity
        - Previews what the article will cover
        - Uses conversational, engaging tone"""
    )
    
    # Build chains
    ideas_chain = ideas_prompt | llm | StrOutputParser()
    outline_chain = outline_prompt | llm | StrOutputParser()
    intro_chain = intro_prompt | llm | StrOutputParser()
    
    def create_content(topic):
        print(f"📝 Content Topic: {topic}")
        
        try:
            # Step 1: Generate ideas
            ideas = ideas_chain.invoke({"topic": topic})
            print(f"💡 Article Ideas:\n{ideas}\n")
            
            # Step 2: Create outline
            outline = outline_chain.invoke({"ideas": ideas})
            print(f"📋 Article Outline:\n{outline}\n")
            
            # Step 3: Write introduction
            introduction = intro_chain.invoke({"outline": outline})
            print(f"✍️ Article Introduction:\n{introduction}")
            
            return {
                "ideas": ideas,
                "outline": outline,
                "introduction": introduction
            }
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    return create_content

# --- Data Analysis Chain ---
def data_analysis_chain():
    """Data processing chain leveraging Gemini's analysis capabilities"""
    
    print("📊 Running Data Analysis Chain with Gemini...")
    
    # Step 1: Data Understanding
    understand_prompt = ChatPromptTemplate.from_template(
        """You are a data analyst. Analyze this text data and identify:

        Data: {raw_data}
        
        1. What type of information is present
        2. Key entities (names, numbers, dates, locations)
        3. Relationships between different pieces of information
        4. Any patterns or trends you notice
        
        Structure your analysis clearly."""
    )
    
    # Step 2: Key Insights Extraction
    insights_prompt = ChatPromptTemplate.from_template(
        """You are a business analyst. Based on this data analysis, extract key insights:

        Data Analysis: {analysis}
        
        Provide:
        1. Top 3 most important findings
        2. Potential implications or significance
        3. Questions this data raises
        4. Recommended next steps
        
        Focus on actionable insights."""
    )
    
    # Step 3: Executive Summary
    summary_prompt = ChatPromptTemplate.from_template(
        """You are an executive consultant. Create a concise executive summary:

        Key Insights: {insights}
        
        Write a 2-3 sentence executive summary that:
        - Highlights the most critical finding
        - States the business impact
        - Suggests one key action item
        
        Keep it executive-level and actionable."""
    )
    
    # Build chains
    understand_chain = understand_prompt | llm | StrOutputParser()
    insights_chain = insights_prompt | llm | StrOutputParser()
    summary_chain = summary_prompt | llm | StrOutputParser()
    
    def analyze_data(raw_data):
        print(f"📝 Analyzing Data: {raw_data[:150]}...")
        
        try:
            # Step 1: Understand data
            analysis = understand_chain.invoke({"raw_data": raw_data})
            print(f"🔍 Data Analysis:\n{analysis}\n")
            
            # Step 2: Extract insights
            insights = insights_chain.invoke({"analysis": analysis})
            print(f"💡 Key Insights:\n{insights}\n")
            
            # Step 3: Create summary
            summary = summary_chain.invoke({"insights": insights})
            print(f"📋 Executive Summary:\n{summary}")
            
            return {
                "analysis": analysis,
                "insights": insights,
                "summary": summary
            }
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    
    return analyze_data

# --- Main Execution ---
def main():
    """Run all examples with Gemini API"""
    
    print("=" * 70)
    print("🚀 PROMPT CHAINING WITH GOOGLE GEMINI")
    print("=" * 70)
    
    # Example 1: Basic Chain
    print("\n" + "=" * 50)
    print("1️⃣  BASIC EXTRACTION & TRANSFORMATION")
    print("=" * 50)
    basic_result = basic_prompt_chain()
    
    # Example 2: Research Chain
    print("\n" + "=" * 50)
    print("2️⃣  RESEARCH ANALYSIS")
    print("=" * 50)
    research_func = gemini_research_chain()
    research_result = research_func("How is artificial intelligence transforming healthcare and what are the main challenges?")
    
    # Example 3: Content Creation
    print("\n" + "=" * 50)
    print("3️⃣  CONTENT CREATION")
    print("=" * 50)
    content_func = content_creation_chain()
    content_result = content_func("sustainable urban development")
    
    # Example 4: Data Analysis
    print("\n" + "=" * 50)
    print("4️⃣  DATA ANALYSIS")
    print("=" * 50)
    data_func = data_analysis_chain()
    sample_data = """
    Q3 2024 Performance Report: GreenTech Solutions
    Revenue: $45.2M (up 28% YoY)
    Solar panel installations: 15,000 units
    Customer satisfaction: 94%
    New markets: Expanded to Texas, Florida, Arizona
    Employee count: 380 (hired 85 new employees)
    R&D investment: $3.2M (7% of revenue)
    Key partnerships: Tesla Energy, SunPower Corp
    Carbon offset achieved: 125,000 tons CO2
    """
    data_result = data_func(sample_data)
    
    print("\n" + "=" * 70)
    print("✅ GEMINI DEMONSTRATION COMPLETE")
    print("=" * 70)

if __name__ == "__main__":
    main()
