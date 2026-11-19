import logging
from config.settings import WHIS_ENV, WHIS_DEBUG, WHIS_NAME
from config.logging_config import setup_logging

def main():
    setup_logging()
    logger = logging.getLogger(WHIS_NAME)
    
    logger.info("WHIS is starting...")
    logger.info(f"Environment: {WHIS_ENV}")
    logger.info(f"Debug: {WHIS_DEBUG}")
    
    from app.ui.window import MainWindow

    logger.info("WHIS desktop interface is ready.")
    MainWindow().run()

if __name__ == "__main__":
    main()