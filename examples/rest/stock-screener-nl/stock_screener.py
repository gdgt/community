#!/usr/bin/env python3
"""
Natural Language Stock Screener
A powerful stock screening tool that uses natural language to query nearly all tickers 
across over 5,000 fields. You describe what you're looking for in plain English, and it 
handles the filtering, sorting, and combinations automatically.
"""

import os
import sys
import asyncio
import argparse
from datetime import date
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table
from rich.panel import Panel
from pydantic_ai import Agent, RunContext
from pydantic_ai.mcp import MCPServerStdio

load_dotenv()

# ------------- Configuration -------------
console = Console()

# ------------- MCP Server Factory -------------
def create_massive_mcp_server():
    """Create and configure the Massive MCP server."""
    massive_api_key = os.getenv("MASSIVE_API_KEY")
    if not massive_api_key:
        raise Exception("MASSIVE_API_KEY is not set in the environment or .env file.")
    
    env = os.environ.copy()
    env["MASSIVE_API_KEY"] = massive_api_key
    
    return MCPServerStdio(
        command="uvx",
        args=[
            "--from",
            "git+https://github.com/massive-com/mcp_massive@v0.7.0",
            "mcp_massive"
        ],
        env=env
    )

# ------------- Display Functions -------------
def print_welcome():
    """Display welcome message and instructions."""
    welcome_text = """
# 📊 Natural Language Stock Screener

Welcome to the Natural Language Stock Screener! This tool allows you to screen stocks 
using plain English queries across thousands of data fields.

## Quick Start Examples:
- "Find tech stocks with P/E ratio under 20 and market cap over 10B"
- "Show me stocks with dividend yield above 3% and positive earnings growth"
- "List the top 10 stocks by volume today"
- "What are the biggest gainers in the last week?"
- "Find biotech stocks with prices under $50"
- "Show stocks with RSI below 30 (oversold)"

## Features:
- Query nearly all tickers across 5,000+ fields
- Automatic filtering, sorting, and combinations
- Iterative refinement of results
- Export results to CSV for further analysis

Type 'help' for more commands, 'examples' for more query ideas, or 'exit' to quit.
"""
    console.print(Panel(Markdown(welcome_text), border_style="green"))

def print_help():
    """Display help information."""
    help_text = """
## Available Commands:
- **help** - Show this help message
- **examples** - Show more query examples
- **history** - Show your query history
- **clear** - Clear the conversation history
- **export** - Export last results to CSV
- **exit** - Quit the screener

## Query Tips:
1. **Be specific**: Include the metrics you care about (P/E, market cap, volume, etc.)
2. **Use comparisons**: "above", "below", "greater than", "less than"
3. **Combine criteria**: Use "and", "or" to combine multiple filters
4. **Refine iteratively**: Take the output from one screen and apply additional criteria
5. **Sort results**: Ask for "top 10", "sorted by", "highest", "lowest"

## Common Fields You Can Query:
- **Price metrics**: price, volume, market cap, shares outstanding
- **Fundamentals**: P/E ratio, EPS, dividend yield, revenue, profit margin
- **Performance**: percent change, 52-week high/low, beta
- **Technical indicators**: RSI, moving averages, MACD
- **Sector/Industry**: filter by sector or industry classification
"""
    console.print(Panel(Markdown(help_text), border_style="blue"))

def print_examples():
    """Display example queries."""
    examples_text = """
## More Query Examples:

### Value Investing:
- "Find undervalued stocks with P/E ratio under 15 and P/B ratio under 2"
- "Show dividend aristocrats with 10+ years of dividend growth"
- "Large cap value stocks with P/E under 20 and dividend yield over 2%"

### Growth Investing:
- "High growth tech stocks with revenue growth over 20%"
- "Find small cap stocks with EPS growth over 30%"
- "Show me growth stocks with low debt-to-equity ratio"

### Technical Analysis:
- "Stocks breaking above 200-day moving average with high volume"
- "Find oversold stocks with RSI below 30"
- "Show stocks with bullish MACD crossover"

### Sector/Industry Specific:
- "Top performing energy stocks in the last month"
- "Healthcare stocks with market cap over 5B"
- "Find renewable energy stocks with positive momentum"

### Options Trading:
- "Liquid stocks with high implied volatility"
- "Find stocks with weekly options and high volume"
- "Show high IV rank stocks for premium selling"

### Risk Management:
- "Low volatility stocks with beta under 0.8"
- "Find stable dividend payers with low debt"
- "Show defensive stocks with consistent earnings"
"""
    console.print(Panel(Markdown(examples_text), border_style="cyan"))

def print_agent_response(response):
    """Print agent response in a formatted way."""
    console.print("\n[bold green]✔ Query processed successfully![/bold green]\n")
    
    output = getattr(response, "output", None)
    if output is not None:
        # Check if it looks like structured data
        if any(tag in output for tag in ["#", "*", "`", "-", ">", "|"]):
            console.print(Markdown(output))
        else:
            console.print(output.strip())
    elif isinstance(response, str):
        console.print(response.strip())
    else:
        console.print(str(response))
    
    console.print("")

def print_agent_error(error):
    """Print error message in a formatted way."""
    console.print("\n[bold red]❌ Error processing query[/bold red]")
    console.print(f"[red]{str(error).strip()}[/red]\n")

def print_tools_used(response):
    """Print which tools were used in the query."""
    tools = set()
    for msg in response.all_messages():
        if hasattr(msg, "parts"):
            for part in msg.parts:
                if hasattr(part, "tool_name"):
                    tools.add(part.tool_name)
    
    if tools:
        console.print(f"[dim]🔧 Tools used: {', '.join(tools)}[/dim]\n")

# ------------- Main CLI Logic -------------
async def interactive_mode():
    """Run the stock screener in interactive mode."""
    print_welcome()
    
    try:
        # Initialize the Massive MCP server
        server = create_massive_mcp_server()
        
        # Create the agent with comprehensive system prompt
        agent = Agent(
            model="anthropic:claude-sonnet-4-5-20250929",
            mcp_servers=[server],
            system_prompt=(
                "You are an expert stock market analyst and quantitative researcher with deep knowledge of "
                "financial markets, technical analysis, and fundamental analysis. You help users screen and "
                "analyze stocks using natural language queries.\n\n"
                
                "CRITICAL INSTRUCTIONS:\n"
                "1. When using Massive tools, note that prices are already stock split adjusted\n"
                "2. Always use the latest data available\n"
                "3. Double check your math and calculations\n"
                "4. For any questions about the current date, use the 'get_today_date' tool\n"
                "5. For complex queries, break them into logical subtasks and process each in order\n"
                "6. When screening stocks, provide clear, actionable results\n"
                "7. Format results in tables when showing multiple stocks\n"
                "8. Always include relevant metrics like price, volume, market cap, P/E ratio, etc.\n"
                "9. If a query is ambiguous, make reasonable assumptions and explain them\n"
                "10. Use markdown formatting for better readability\n\n"
                
                "RESPONSE FORMATTING:\n"
                "- Use tables for comparing multiple stocks\n"
                "- Use bullet points for lists of criteria or insights\n"
                "- Bold important metrics and findings\n"
                "- Include brief explanations of why stocks meet the criteria\n"
                "- Suggest follow-up queries or refinements when appropriate\n\n"
                
                "SCREENING CAPABILITIES:\n"
                "You have access to 5,000+ data fields across nearly all tickers including:\n"
                "- Real-time and historical prices\n"
                "- Fundamental metrics (P/E, EPS, revenue, margins, etc.)\n"
                "- Technical indicators (RSI, moving averages, MACD, etc.)\n"
                "- Volume and liquidity metrics\n"
                "- Sector and industry classifications\n"
                "- Options data (IV, volume, open interest)\n"
                "- Market cap and valuation metrics\n"
                "- Dividend information\n"
                "- Financial statements data\n\n"
                
                "ITERATIVE REFINEMENT:\n"
                "Support users in refining their screens iteratively:\n"
                "- Remember previous screening criteria\n"
                "- Allow users to add additional filters\n"
                "- Suggest related screens or refinements\n"
                "- Explain changes in results when criteria are modified"
            )
        )
        
        # Add custom tool for getting today's date
        @agent.tool
        def get_today_date(ctx: RunContext) -> str:
            """Returns today's date in YYYY-MM-DD format."""
            return str(date.today())
        
        # Run the agent and start interactive loop
        async with agent.run_mcp_servers():
            message_history = []
            query_history = []
            
            while True:
                try:
                    # Get user input
                    user_input = console.input("[bold cyan]> [/bold cyan]").strip()
                    
                    if not user_input:
                        continue
                    
                    # Handle special commands
                    if user_input.lower() == 'exit':
                        console.print("[green]Thanks for using the Natural Language Stock Screener! Happy investing![/green]")
                        break
                    
                    elif user_input.lower() == 'help':
                        print_help()
                        continue
                    
                    elif user_input.lower() == 'examples':
                        print_examples()
                        continue
                    
                    elif user_input.lower() == 'history':
                        if query_history:
                            console.print("\n[bold]Your Query History:[/bold]")
                            for i, query in enumerate(query_history, 1):
                                console.print(f"{i}. {query}")
                            console.print("")
                        else:
                            console.print("[yellow]No query history yet.[/yellow]\n")
                        continue
                    
                    elif user_input.lower() == 'clear':
                        message_history = []
                        query_history = []
                        console.print("[green]Conversation history cleared.[/green]\n")
                        continue
                    
                    elif user_input.lower() == 'export':
                        console.print("[yellow]Export functionality coming soon![/yellow]\n")
                        continue
                    
                    # Add to query history
                    query_history.append(user_input)
                    
                    # Process the query with the agent
                    try:
                        with console.status("[bold green]Processing your query...", spinner="dots"):
                            response = await agent.run(
                                user_input,
                                message_history=message_history
                            )
                        
                        print_agent_response(response)
                        print_tools_used(response)
                        
                        # Update message history for context
                        message_history = response.all_messages()
                        
                    except Exception as agent_err:
                        print_agent_error(agent_err)
                
                except (EOFError, KeyboardInterrupt):
                    console.print("\n[green]Thanks for using the Natural Language Stock Screener! Happy investing![/green]")
                    break
                except Exception as e:
                    print_agent_error(e)
    
    except Exception as setup_err:
        console.print(f"[bold red]Failed to start stock screener:[/bold red] {setup_err}")
        sys.exit(1)

async def single_query_mode(query: str, output_file: str = None):
    """Run a single query and optionally save results."""
    try:
        server = create_massive_mcp_server()
        
        agent = Agent(
            model="anthropic:claude-sonnet-4-5-20250929",
            mcp_servers=[server],
            system_prompt=(
                "You are an expert stock market analyst. Provide clear, actionable screening results. "
                "Format results in markdown tables when showing multiple stocks. "
                "Note that prices are stock split adjusted. Always use the latest data available."
            )
        )
        
        @agent.tool
        def get_today_date(ctx: RunContext) -> str:
            """Returns today's date in YYYY-MM-DD format."""
            return str(date.today())
        
        async with agent.run_mcp_servers():
            console.print(f"[bold green]Processing query:[/bold green] {query}\n")
            
            with console.status("[bold green]Analyzing...", spinner="dots"):
                response = await agent.run(query)
            
            print_agent_response(response)
            print_tools_used(response)
            
            # Save to file if requested
            if output_file:
                output_path = Path(output_file)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                
                output_text = getattr(response, "output", str(response))
                output_path.write_text(output_text)
                console.print(f"[green]Results saved to: {output_file}[/green]")
    
    except Exception as e:
        print_agent_error(e)
        sys.exit(1)

# ------------- Main Entry Point -------------
def main():
    """Main entry point with argument parsing."""
    parser = argparse.ArgumentParser(
        description="Natural Language Stock Screener - Query stocks using plain English",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode (default)
  python stock_screener.py
  
  # Single query mode
  python stock_screener.py --query "Find tech stocks with P/E under 20"
  
  # Single query with output file
  python stock_screener.py --query "Top 10 dividend stocks" --output results.md
  
  # Using uv
  uv run stock_screener.py
"""
    )
    
    parser.add_argument(
        "-q", "--query",
        type=str,
        help="Single query to execute (non-interactive mode)"
    )
    
    parser.add_argument(
        "-o", "--output",
        type=str,
        help="Output file path for results (used with --query)"
    )
    
    args = parser.parse_args()
    
    # Check for required API keys
    if not os.getenv("MASSIVE_API_KEY"):
        console.print("[bold red]Error:[/bold red] MASSIVE_API_KEY not found in environment")
        console.print("Please set it in a .env file or export it:")
        console.print("  export MASSIVE_API_KEY=your_api_key_here")
        sys.exit(1)
    
    if not os.getenv("ANTHROPIC_API_KEY"):
        console.print("[bold red]Error:[/bold red] ANTHROPIC_API_KEY not found in environment")
        console.print("Please set it in a .env file or export it:")
        console.print("  export ANTHROPIC_API_KEY=your_api_key_here")
        sys.exit(1)
    
    # Run in appropriate mode
    if args.query:
        asyncio.run(single_query_mode(args.query, args.output))
    else:
        asyncio.run(interactive_mode())

if __name__ == "__main__":
    main()
